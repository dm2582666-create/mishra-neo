#!/usr/bin/env python3
"""
Mishra Neo - Decoder-Only Transformer Architecture (`model.py`)

A clean, modern Llama-inspired causal language model implemented in PyTorch:
    - RMSNorm (float32-stabilized for fp16/bf16 training)
    - Rotary Positional Embeddings (RoPE)
    - Grouped-Query Attention (GQA) with PyTorch SDPA (Flash Attention ready)
    - SwiGLU Feed-Forward Network
    - KV-Cache for fast autoregressive inference
    - Weight tying & optional gradient checkpointing
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MishraNeoConfig:
    model_name: str = "mishra-neo-88m"
    vocab_size: int = 16384
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    intermediate_size: int = 2048
    max_seq_len: int = 512
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    dropout: float = 0.05
    tie_embeddings: bool = True
    bias: bool = False
    pad_token_id: int = 0
    unk_token_id: int = 1
    bos_token_id: int = 2
    eos_token_id: int = 3

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        head_dim = self.dim // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @classmethod
    def from_dict(cls, data: Dict) -> "MishraNeoConfig":
        # Supports both nested {"model": {...}} config.json and flat dicts
        model_data = data.get("model", data)
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in model_data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "MishraNeoConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> Dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Normalization & Rotary Positional Embeddings (RoPE)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in fp32 for stability)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(input_dtype)


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine frequencies for Rotary Positional Embeddings."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (max_seq_len, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to query and key tensors.
    q, k shape: (batch, n_heads, seq_len, head_dim)
    cos, sin shape: (seq_len, head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype, device=q.device)
    sin = sin.unsqueeze(0).unsqueeze(0).to(dtype=q.dtype, device=q.device)
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value heads for Grouped-Query Attention (GQA)."""
    if n_rep == 1:
        return x
    batch, n_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
        .reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)
    )


# ---------------------------------------------------------------------------
# Attention & SwiGLU Feed-Forward Blocks
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    """Multi-Head / Grouped-Query Causal Self-Attention with RoPE and KV-Cache."""

    def __init__(self, config: MishraNeoConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.n_rep = config.n_heads // config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.wq = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=config.bias)
        self.wk = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=config.bias)
        self.wv = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=config.bias)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch, seq_len, _ = x.shape

        q = self.wq(x).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        new_cache = (k, v) if use_cache else None

        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)

        dropout_p = self.dropout if self.training else 0.0
        total_kv_len = k_exp.shape[2]

        if kv_cache is None:
            # Standard causal prefill / training (supports FlashAttention via SDPA)
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        elif seq_len == 1:
            # Single-token autoregressive decode sees all cached keys + itself
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        else:
            # Chunked prefill with existing cache: construct explicit causal mask
            past_len = total_kv_len - seq_len
            mask = torch.ones((seq_len, total_kv_len), dtype=torch.bool, device=x.device)
            causal_part = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device))
            mask[:, past_len:] = causal_part
            out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=mask, dropout_p=0.0, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        out = self.resid_dropout(self.wo(out))
        return out, new_cache


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: down(silu(gate(x)) * up(x))."""

    def __init__(self, config: MishraNeoConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.dim, config.intermediate_size, bias=config.bias)
        self.w_up = nn.Linear(config.dim, config.intermediate_size, bias=config.bias)
        self.w_down = nn.Linear(config.intermediate_size, config.dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(hidden))


class MishraNeoBlock(nn.Module):
    """Pre-norm Transformer decoder block."""

    def __init__(self, config: MishraNeoConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_cache = self.attn(
            self.attn_norm(x), cos, sin, kv_cache=kv_cache, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


# ---------------------------------------------------------------------------
# Full Mishra Neo Causal Language Model
# ---------------------------------------------------------------------------

class MishraNeoModel(nn.Module):
    """Mishra Neo: Custom Llama-style Decoder-Only Language Model."""

    def __init__(self, config: MishraNeoConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim, padding_idx=config.pad_token_id)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MishraNeoBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # Precompute RoPE buffers (not persistent so checkpoint stays lean & seq-len flexible)
        cos, sin = precompute_rope_cache(config.max_seq_len, config.head_dim, config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections for stable deep training
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])

    def _ensure_rope_length(self, required_len: int, device: torch.device) -> None:
        if required_len > self.rope_cos.shape[0] or self.rope_cos.device != device:
            new_len = max(required_len, self.config.max_seq_len)
            cos, sin = precompute_rope_cache(
                new_len, self.config.head_dim, self.config.rope_theta, device=device
            )
            self.rope_cos = cos
            self.rope_sin = sin

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Args:
            input_ids: Long tensor of shape (batch, seq_len).
            targets: Optional shifted target IDs of shape (batch, seq_len) for cross-entropy loss.
            kv_caches: Optional list of (k, v) caches per layer for fast generation.
            use_cache: Whether to return updated KV caches.

        Returns:
            (logits, loss, new_kv_caches)
        """
        batch, seq_len = input_ids.shape
        start_pos = kv_caches[0][0].shape[2] if kv_caches is not None and len(kv_caches) > 0 else 0
        total_len = start_pos + seq_len

        self._ensure_rope_length(total_len, input_ids.device)
        cos = self.rope_cos[start_pos:total_len]
        sin = self.rope_sin[start_pos:total_len]

        x = self.emb_dropout(self.tok_embeddings(input_ids))
        new_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:
                x, updated = grad_checkpoint(
                    layer, x, cos, sin, None, False, use_reentrant=False
                )
            else:
                x, updated = layer(x, cos, sin, kv_cache=layer_cache, use_cache=use_cache)
            if new_caches is not None and updated is not None:
                new_caches.append(updated)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=self.config.pad_token_id,
            )

        return logits, loss, new_caches

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        generated_ids: torch.Tensor,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> torch.Tensor:
        """Apply repetition penalty, temperature, top-k, and top-p (nucleus) sampling."""
        logits = logits.float().clone()

        # Repetition penalty (only penalize unique tokens already seen in the sequence)
        if repetition_penalty != 1.0 and generated_ids.numel() > 0:
            for b in range(logits.size(0)):
                seen_tokens = torch.unique(generated_ids[b])
                scores = logits[b, seen_tokens]
                logits[b, seen_tokens] = torch.where(
                    scores < 0, scores * repetition_penalty, scores / repetition_penalty
                )

        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature

        # Top-K filtering
        if top_k > 0 and top_k < logits.size(-1):
            top_vals, _ = torch.topk(logits, top_k, dim=-1)
            threshold = top_vals[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        # Top-P (nucleus) filtering
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)

            sorted_mask = cum_probs > top_p
            # Always keep at least the top token
            sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
            sorted_mask[:, 0] = False

            mask = torch.zeros_like(sorted_mask).scatter_(1, sorted_indices, sorted_mask)
            logits = logits.masked_fill(mask, float("-inf"))

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate_stream(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        stop_token_ids: Optional[List[int]] = None,
    ) -> Generator[int, None, None]:
        """Yield generated token IDs one by one using KV-caching (batch size 1)."""
        self.eval()
        stop_set = set(stop_token_ids or [self.config.eos_token_id])
        max_ctx = self.config.max_seq_len

        # Crop prompt to max_seq_len if needed
        idx = input_ids[:, -max_ctx:]
        logits, _, kv_caches = self.forward(idx, use_cache=True)
        generated = idx

        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            next_token = self._sample_next_token(
                next_logits,
                generated,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            tok_id = int(next_token.item())
            if tok_id in stop_set:
                break

            yield tok_id
            generated = torch.cat((generated, next_token), dim=1)

            # Respect context window cleanly (reset cache with sliding window if exceeded)
            if generated.shape[1] >= max_ctx:
                ctx_slice = generated[:, -(max_ctx - 1) :]
                logits, _, kv_caches = self.forward(ctx_slice, use_cache=True)
            else:
                logits, _, kv_caches = self.forward(
                    next_token, kv_caches=kv_caches, use_cache=True
                )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        stop_token_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """Generate token sequence returning full tensor (prompt + completion)."""
        tokens = list(
            self.generate_stream(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_token_ids=stop_token_ids,
            )
        )
        if not tokens:
            return input_ids
        new_tensor = torch.tensor([tokens], dtype=torch.long, device=input_ids.device)
        return torch.cat((input_ids, new_tensor), dim=1)

    def count_parameters(self) -> Dict[str, int]:
        """Count unique total and trainable parameters accurately (accounting for weight tying)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    cfg_path = Path("config.json")
    cfg = MishraNeoConfig.from_json(cfg_path) if cfg_path.exists() else MishraNeoConfig()
    model = MishraNeoModel(cfg)
    params = model.count_parameters()
    print(f"Model Name       : {cfg.model_name}")
    print(f"Total Parameters : {params['total']:,} ({params['total'] / 1e6:.2f}M)")
    print(f"Trainable Params : {params['trainable']:,}")
    print(f"Layers / Heads   : {cfg.n_layers} layers | {cfg.n_heads} Q-heads / {cfg.n_kv_heads} KV-heads")
    print(f"Dim / FFN / Ctx  : {cfg.dim} / {cfg.intermediate_size} / {cfg.max_seq_len}")

    dummy_x = torch.randint(0, cfg.vocab_size, (2, 32))
    dummy_y = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss, _ = model(dummy_x, targets=dummy_y)
    print(f"Forward OK       : logits={tuple(logits.shape)}, loss={loss.item():.4f}")
