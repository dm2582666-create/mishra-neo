#!/usr/bin/env python3
"""
Mishra Neo - Custom Byte-Level BPE Tokenizer Trainer (`train_tokenizer.py`)

Trains a Byte-Pair Encoding (BPE) tokenizer from scratch on `corpus.txt`
using Hugging Face `tokenizers`, optimized for English, Hindi (Devanagari),
Hinglish, and code.

Outputs:
    - vocab.json
    - merges.txt
    - tokenizer.json (bundled fast tokenizer config for seamless loading)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


DEFAULT_SPECIAL_TOKENS: List[str] = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]


def load_config(config_path: str) -> Dict:
    path = Path(config_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def train_bpe_tokenizer(
    corpus_path: Path,
    output_dir: Path,
    vocab_size: int = 16384,
    min_frequency: int = 2,
    special_tokens: List[str] | None = None,
) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer supporting English, Hindi/Devanagari, Hinglish, and code."""
    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found: {corpus_path}. "
            "Run `python data_collector.py` first to build corpus.txt."
        )

    corpus_size = corpus_path.stat().st_size
    if corpus_size == 0:
        raise ValueError(f"Corpus file is empty: {corpus_path}")

    special_tokens = special_tokens or list(DEFAULT_SPECIAL_TOKENS)

    # Byte-level BPE prevents unknown tokens across English, Devanagari, Hinglish, and code
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print(f"[Mishra Neo] Training BPE tokenizer on: {corpus_path} ({corpus_size / 1024:.2f} KB)")
    print(f"[Mishra Neo] Target vocab_size={vocab_size}, min_frequency={min_frequency}")
    tokenizer.train(files=[str(corpus_path)], trainer=trainer)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save classic vocab.json and merges.txt
    saved_files = tokenizer.model.save(str(output_dir))
    # Save complete fast tokenizer JSON (preserves normalizer/pre-tokenizer/special tokens)
    tokenizer_json_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_json_path))

    # Persist metadata mapping for easy inspection
    meta_path = output_dir / "tokenizer_meta.json"
    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": {tok: tokenizer.token_to_id(tok) for tok in special_tokens},
        "files": [str(Path(f).name) for f in saved_files] + [tokenizer_json_path.name],
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Mishra Neo] Saved vocab.json, merges.txt, and tokenizer.json to: {output_dir.resolve()}")
    print(f"[Mishra Neo] Final vocabulary size: {tokenizer.get_vocab_size()}")
    return tokenizer


def run_sanity_check(tokenizer: Tokenizer) -> None:
    """Verify round-trip encode/decode across English, Hinglish, Hindi, and Python code."""
    samples = [
        ("English", "Hello! Mishra Neo is a custom decoder-only Transformer trained from scratch."),
        ("Hinglish", "Namaste dost! Machine learning aur AI seekhna bahut interesting hota hai."),
        ("Hindi", "कृत्रिम बुद्धिमत्ता भविष्य की सबसे महत्वपूर्ण तकनीक है।"),
        ("Code", "def attention(q, k, v):\n    return softmax(q @ k.T) @ v"),
        ("Chat", "<|user|>\nKaise ho?\n<|assistant|>\nMain theek hoon!\n<|end|>"),
    ]

    print("\n--- Tokenizer Sanity Check ---")
    for label, text in samples:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded.ids, skip_special_tokens=False)
        ratio = len(text) / max(len(encoded.ids), 1)
        exact_match = (decoded == text)
        print(
            f"[{label:8s}] chars={len(text):3d} | tokens={len(encoded.ids):3d} | "
            f"chars/tok={ratio:.2f} | roundtrip_ok={exact_match}"
        )
    print("------------------------------\n")


def load_mishra_tokenizer(
    tokenizer_json_path: str = "tokenizer.json",
    vocab_path: str = "vocab.json",
    merges_path: str = "merges.txt",
    special_tokens: List[str] | None = None,
) -> Tokenizer:
    """Load Mishra Neo tokenizer from tokenizer.json or fallback to vocab.json + merges.txt."""
    tok_json = Path(tokenizer_json_path)
    if tok_json.exists():
        return Tokenizer.from_file(str(tok_json))

    v_path = Path(vocab_path)
    m_path = Path(merges_path)
    if v_path.exists() and m_path.exists():
        tokenizer = Tokenizer(models.BPE.from_file(str(v_path), str(m_path), unk_token="<|unk|>"))
        tokenizer.normalizer = normalizers.NFC()
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.add_special_tokens(special_tokens or list(DEFAULT_SPECIAL_TOKENS))
        return tokenizer

    raise FileNotFoundError(
        f"Tokenizer files not found ({tok_json}, {v_path}, {m_path}). "
        "Run `python train_tokenizer.py` first."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train custom BPE tokenizer for Mishra Neo")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--corpus", type=str, default=None, help="Path to input corpus.txt")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save vocab.json and merges.txt")
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocabulary size")
    parser.add_argument("--min-frequency", type=int, default=None, help="Override minimum token frequency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    tok_cfg = cfg.get("tokenizer", {})
    model_cfg = cfg.get("model", {})

    corpus_path = Path(args.corpus or tok_cfg.get("corpus_path", "corpus.txt"))
    output_dir = Path(args.output_dir or tok_cfg.get("output_dir", "."))
    vocab_size = args.vocab_size or int(tok_cfg.get("vocab_size", model_cfg.get("vocab_size", 16384)))
    min_frequency = args.min_frequency or int(tok_cfg.get("min_frequency", 2))
    special_tokens = tok_cfg.get("special_tokens", DEFAULT_SPECIAL_TOKENS)

    try:
        tokenizer = train_bpe_tokenizer(
            corpus_path=corpus_path,
            output_dir=output_dir,
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
        )
        run_sanity_check(tokenizer)
    except Exception as exc:
        print(f"[ERROR] Tokenizer training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
