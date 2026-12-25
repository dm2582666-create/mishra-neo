#!/usr/bin/env python3
"""
Mishra Neo - Training Pipeline (`train.py`)

Optimized for free/low-cost single-GPU environments (Kaggle T4, Google Colab):
    - Automatic mixed precision (`bf16` on Ampere+, `fp16` + GradScaler on T4/Volta)
    - Gradient accumulation & gradient norm clipping
    - Optional gradient checkpointing for lower VRAM usage
    - Cosine learning rate decay with linear warmup
    - Validation loss & perplexity evaluation
    - CSV + console loss logging and automatic/resumable checkpointing (`mishra_neo_model.pt`)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import MishraNeoConfig, MishraNeoModel
from train_tokenizer import load_mishra_tokenizer


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> Dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_device_and_precision(requested_precision: str = "auto") -> Tuple[torch.device, str, torch.dtype]:
    """Select optimal device and AMP precision (T4 uses fp16, Ampere+ uses bf16)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        bf16_supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        if requested_precision == "auto":
            precision = "bf16" if bf16_supported else "fp16"
        else:
            precision = requested_precision.lower()
            if precision == "bf16" and not bf16_supported:
                print("[WARN] bf16 not supported on this GPU; falling back to fp16.")
                precision = "fp16"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        precision = "fp32" if requested_precision == "auto" else requested_precision.lower()
        if precision not in ("fp32", "fp16"):
            precision = "fp32"
    else:
        device = torch.device("cpu")
        precision = "fp32"

    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    return device, precision, dtype_map.get(precision, torch.float32)


def make_autocast(device: torch.device, precision: str, amp_dtype: torch.dtype):
    """Cross-version PyTorch autocast context manager."""
    if precision == "fp32" or device.type == "cpu":
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)


def make_grad_scaler(device: torch.device, precision: str):
    """Cross-version GradScaler (enabled only for CUDA fp16)."""
    enabled = device.type == "cuda" and precision == "fp16"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def get_cosine_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PackedTokenDataset(Dataset):
    """Contiguous packed token chunks for maximum GPU utilization without wasted padding."""

    def __init__(self, token_ids: List[int], seq_len: int, stride: Optional[int] = None) -> None:
        self.seq_len = seq_len
        self.block_size = seq_len + 1
        self.tokens = torch.tensor(token_ids, dtype=torch.long)

        if len(self.tokens) < self.block_size:
            raise ValueError(
                f"Not enough tokens ({len(self.tokens)}) for seq_len={seq_len}. "
                "Collect more text in corpus.txt or lower max_seq_len."
            )

        self.stride = stride if stride is not None else seq_len
        self.starts = list(range(0, len(self.tokens) - self.block_size + 1, self.stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        chunk = self.tokens[start : start + self.block_size]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def tokenize_corpus(
    corpus_path: Path,
    tokenizer,
    eos_token_id: int,
    bos_token_id: int,
) -> List[int]:
    """Tokenize corpus.txt paragraph-by-paragraph with EOS separators."""
    raw_text = corpus_path.read_text(encoding="utf-8", errors="ignore")
    documents = [doc.strip() for doc in raw_text.split("\n\n") if doc.strip()]
    if not documents:
        raise ValueError(f"Corpus file is empty or contains only whitespace: {corpus_path}")

    all_ids: List[int] = []
    for doc in tqdm(documents, desc="Tokenizing corpus", unit="doc"):
        ids = tokenizer.encode(doc).ids
        if ids:
            all_ids.append(bos_token_id)
            all_ids.extend(ids)
            all_ids.append(eos_token_id)

    return all_ids


def build_dataloaders(
    token_ids: List[int],
    seq_len: int,
    batch_size: int,
    val_split: float = 0.05,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """Create packed train and validation DataLoaders safely even on smaller corpora."""
    min_required = seq_len + 1
    if len(token_ids) < min_required:
        # Pad/adapt gracefully only if corpus is tiny
        raise ValueError(
            f"Corpus produced only {len(token_ids)} tokens, which is smaller than "
            f"max_seq_len + 1 ({min_required}). Run data_collector.py to gather more text."
        )

    split_idx = int(len(token_ids) * (1.0 - val_split))
    val_tokens = token_ids[split_idx:]
    train_tokens = token_ids[:split_idx]

    # Ensure validation split has at least one block if corpus is small
    if len(val_tokens) < min_required:
        train_tokens = token_ids
        val_tokens = []

    train_stride = seq_len
    if len(train_tokens) < seq_len * batch_size * 2:
        # Use overlapping stride on small datasets to give meaningful mini-batches
        train_stride = max(1, seq_len // 2)

    train_ds = PackedTokenDataset(train_tokens, seq_len=seq_len, stride=train_stride)
    val_ds = PackedTokenDataset(val_tokens, seq_len=seq_len, stride=seq_len) if val_tokens else None

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=min(batch_size, len(val_ds)),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        if val_ds is not None and len(val_ds) > 0
        else None
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Optimizer & Evaluation
# ---------------------------------------------------------------------------

def configure_optimizer(
    model: MishraNeoModel,
    learning_rate: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """Create AdamW optimizer separating decayed weights from norms/biases."""
    decay_params: List[torch.nn.Parameter] = []
    nodecay_params: List[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    fused_available = device.type == "cuda" and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    extra_kwargs = {"fused": True} if fused_available else {}
    return torch.optim.AdamW(
        param_groups,
        lr=learning_rate,
        betas=(beta1, beta2),
        eps=1e-8,
        **extra_kwargs,
    )


@torch.no_grad()
def evaluate_model(
    model: MishraNeoModel,
    val_loader: Optional[DataLoader],
    device: torch.device,
    precision: str,
    amp_dtype: torch.dtype,
    max_batches: int = 20,
) -> Optional[float]:
    """Compute average cross-entropy validation loss."""
    if val_loader is None:
        return None

    model.eval()
    total_loss = 0.0
    count = 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with make_autocast(device, precision, amp_dtype):
            _, loss, _ = model(x, targets=y)
        if loss is not None:
            total_loss += float(loss.item())
            count += 1

    model.train()
    if count == 0:
        return None
    return total_loss / count


def save_checkpoint(
    path: Path,
    model: MishraNeoModel,
    optimizer: torch.optim.Optimizer,
    scaler,
    config: MishraNeoConfig,
    global_step: int,
    epoch: int,
    best_val_loss: float,
    train_loss: float,
) -> None:
    """Save full training checkpoint for inference and resumable training."""
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config.to_dict(),
        "step": global_step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "train_loss": train_loss,
    }
    torch.save(checkpoint, path)


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Mishra Neo LLM from scratch")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--corpus", type=str, default=None, help="Override corpus.txt path")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after N optimizer steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro batch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=None, help="Override peak learning rate")
    parser.add_argument("--precision", type=str, default=None, choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from checkpoint path")
    parser.add_argument("--output", type=str, default=None, help="Output model checkpoint path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})
    model_cfg = MishraNeoConfig.from_dict(cfg)

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    precision_req = args.precision or train_cfg.get("precision", "auto")
    device, precision, amp_dtype = resolve_device_and_precision(precision_req)

    # Hyperparameters
    corpus_path = Path(args.corpus or train_cfg.get("corpus_path", "corpus.txt"))
    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 3))
    max_steps = args.max_steps if args.max_steps is not None else int(train_cfg.get("max_steps", -1))
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 8))
    grad_accum = args.grad_accum if args.grad_accum is not None else int(train_cfg.get("grad_accum_steps", 4))
    max_lr = args.lr if args.lr is not None else float(train_cfg.get("learning_rate", 3e-4))
    min_lr = float(train_cfg.get("min_lr", max_lr * 0.1))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    weight_decay = float(train_cfg.get("weight_decay", 0.1))
    beta1 = float(train_cfg.get("beta1", 0.9))
    beta2 = float(train_cfg.get("beta2", 0.95))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    val_split = float(train_cfg.get("val_split", 0.05))
    eval_interval = int(train_cfg.get("eval_interval", 200))
    eval_batches = int(train_cfg.get("eval_batches", 20))
    save_interval = int(train_cfg.get("save_interval", 500))
    log_interval = int(train_cfg.get("log_interval", 20))
    num_workers = int(train_cfg.get("num_workers", 2)) if device.type == "cuda" else 0
    use_grad_ckpt = args.gradient_checkpointing or bool(train_cfg.get("gradient_checkpointing", False))

    ckpt_path = Path(args.output or train_cfg.get("checkpoint_path", "mishra_neo_model.pt"))
    best_ckpt_path = Path(train_cfg.get("best_checkpoint_path", "mishra_neo_best.pt"))
    log_dir = Path(train_cfg.get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_log_path = log_dir / "training_log.csv"

    print("=" * 72)
    print("Mishra Neo - Training Pipeline")
    print(f"Device          : {device} | Precision: {precision} ({amp_dtype})")
    print(f"Corpus          : {corpus_path}")
    print(f"Checkpoint      : {ckpt_path}")
    print("=" * 72)

    # Load tokenizer
    tokenizer = load_mishra_tokenizer(
        tokenizer_json_path=train_cfg.get("tokenizer_json_path", "tokenizer.json"),
        vocab_path=train_cfg.get("vocab_path", "vocab.json"),
        merges_path=train_cfg.get("merges_path", "merges.txt"),
    )
    tok_vocab_size = tokenizer.get_vocab_size()
    if tok_vocab_size > model_cfg.vocab_size:
        print(
            f"[INFO] Updating model vocab_size from {model_cfg.vocab_size} "
            f"to tokenizer vocab_size {tok_vocab_size}."
        )
        model_cfg.vocab_size = tok_vocab_size

    # Sync special token IDs from tokenizer if present
    for attr, tok_str in [
        ("pad_token_id", "<|pad|>"),
        ("unk_token_id", "<|unk|>"),
        ("bos_token_id", "<|bos|>"),
        ("eos_token_id", "<|eos|>"),
    ]:
        tok_id = tokenizer.token_to_id(tok_str)
        if tok_id is not None:
            setattr(model_cfg, attr, int(tok_id))

    # Prepare tokenized data
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus not found: {corpus_path}. Run `python data_collector.py` first."
        )

    token_ids = tokenize_corpus(
        corpus_path=corpus_path,
        tokenizer=tokenizer,
        eos_token_id=model_cfg.eos_token_id,
        bos_token_id=model_cfg.bos_token_id,
    )
    print(f"[INFO] Total corpus tokens: {len(token_ids):,}")

    train_loader, val_loader = build_dataloaders(
        token_ids=token_ids,
        seq_len=model_cfg.max_seq_len,
        batch_size=batch_size,
        val_split=val_split,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max_steps if max_steps > 0 else steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    print(
        f"[INFO] Train batches/epoch={len(train_loader)} | grad_accum={grad_accum} | "
        f"eff_batch={batch_size * grad_accum} | total_steps={total_steps} | warmup={warmup_steps}"
    )

    # Initialize model & optimizer
    model = MishraNeoModel(model_cfg).to(device)
    model.gradient_checkpointing = use_grad_ckpt
    params = model.count_parameters()
    print(
        f"[INFO] Model '{model_cfg.model_name}' initialized: "
        f"{params['total']:,} params ({params['total'] / 1e6:.2f}M)"
    )

    optimizer = configure_optimizer(model, max_lr, weight_decay, beta1, beta2, device)
    scaler = make_grad_scaler(device, precision)

    global_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    last_train_loss = float("inf")

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        global_step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[INFO] Resumed from {resume_path} at step={global_step}, epoch={start_epoch}")

    # Open CSV loss log
    csv_exists = csv_log_path.exists() and args.resume is not None
    csv_file = csv_log_path.open("a" if csv_exists else "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(["step", "epoch", "train_loss", "val_loss", "val_ppl", "lr", "elapsed_sec"])

    start_time = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    current_epoch = start_epoch
    try:
        progress = tqdm(total=total_steps, initial=global_step, desc="Training Mishra Neo", unit="step")
        running_loss = 0.0
        micro_count = 0

        for epoch in range(start_epoch, epochs if max_steps <= 0 else 10**6):
            current_epoch = epoch
            for batch_idx, (x, y) in enumerate(train_loader):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with make_autocast(device, precision, amp_dtype):
                    _, loss, _ = model(x, targets=y)
                    assert loss is not None
                    scaled_loss = loss / grad_accum

                scaler.scale(scaled_loss).backward()
                running_loss += float(loss.item())
                micro_count += 1

                is_step_boundary = (micro_count % grad_accum == 0) or (batch_idx + 1 == len(train_loader))
                if not is_step_boundary:
                    continue

                lr = get_cosine_lr(global_step, warmup_steps, total_steps, max_lr, min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                last_train_loss = running_loss / max(micro_count, 1)
                running_loss = 0.0
                micro_count = 0
                global_step += 1
                progress.update(1)
                progress.set_postfix(loss=f"{last_train_loss:.4f}", lr=f"{lr:.2e}")

                elapsed = time.time() - start_time
                val_loss_val: Optional[float] = None

                if global_step % eval_interval == 0 or global_step == total_steps:
                    val_loss_val = evaluate_model(
                        model, val_loader, device, precision, amp_dtype, max_batches=eval_batches
                    )
                    if val_loss_val is not None:
                        ppl = math.exp(min(val_loss_val, 20.0))
                        tqdm.write(
                            f"[Step {global_step:5d}/{total_steps}] epoch={epoch + 1} | "
                            f"train_loss={last_train_loss:.4f} | val_loss={val_loss_val:.4f} | "
                            f"val_ppl={ppl:.2f} | lr={lr:.2e}"
                        )
                        if val_loss_val < best_val_loss:
                            best_val_loss = val_loss_val
                            save_checkpoint(
                                best_ckpt_path,
                                model,
                                optimizer,
                                scaler,
                                model_cfg,
                                global_step,
                                epoch,
                                best_val_loss,
                                last_train_loss,
                            )
                            tqdm.write(f"  -> Saved new best checkpoint to {best_ckpt_path}")

                if global_step % log_interval == 0 or val_loss_val is not None or global_step == total_steps:
                    ppl_str = f"{math.exp(min(val_loss_val, 20.0)):.2f}" if val_loss_val is not None else ""
                    val_str = f"{val_loss_val:.4f}" if val_loss_val is not None else ""
                    csv_writer.writerow(
                        [global_step, epoch + 1, f"{last_train_loss:.4f}", val_str, ppl_str, f"{lr:.6e}", f"{elapsed:.1f}"]
                    )
                    csv_file.flush()

                if global_step % save_interval == 0:
                    save_checkpoint(
                        ckpt_path,
                        model,
                        optimizer,
                        scaler,
                        model_cfg,
                        global_step,
                        epoch,
                        best_val_loss,
                        last_train_loss,
                    )
                    tqdm.write(f"  -> Periodic checkpoint saved to {ckpt_path}")

                if max_steps > 0 and global_step >= total_steps:
                    break

            if max_steps > 0 and global_step >= total_steps:
                break

        progress.close()

    except KeyboardInterrupt:
        print("\n[WARN] Training interrupted by user. Saving latest checkpoint...")
    finally:
        csv_file.close()
        save_checkpoint(
            ckpt_path,
            model,
            optimizer,
            scaler,
            model_cfg,
            global_step,
            current_epoch,
            best_val_loss,
            last_train_loss,
        )
        print(f"[INFO] Final model checkpoint saved to: {ckpt_path.resolve()}")
        print(f"[INFO] Training logs saved to       : {csv_log_path.resolve()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
