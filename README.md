# Mishra Neo — Custom LLM From Scratch

**Mishra Neo** is a modular, production-ready decoder-only Large Language Model built from scratch with **PyTorch** and **Hugging Face `tokenizers`**. Its architecture follows modern Llama design choices (**RMSNorm**, **RoPE**, **Grouped-Query Attention with SDPA/FlashAttention**, **SwiGLU**, and **KV-caching**) and is sized (~88.1M parameters by default) to train cleanly on free or low-cost single GPUs such as **Kaggle T4** or **Google Colab**.

It natively supports **English**, **Hinglish**, **Hindi (Devanagari)**, and **code**.

---

## Folder Structure

```text
mishra_neo/
├── requirements.txt       # Python dependencies
├── config.json            # Model architecture, scraper, training & generation config
├── data_collector.py      # 3-tier fallback scraper (SearXNG -> DuckDuckGo -> Wikipedia)
├── train_tokenizer.py     # Custom Byte-Level BPE tokenizer trainer (vocab.json + merges.txt)
├── model.py               # Mishra Neo Transformer (RMSNorm, RoPE, GQA, SwiGLU, KV-cache)
├── train.py               # Mixed-precision training loop, scheduler, eval & checkpointing
├── chat.py                # Streaming CLI chat and Gradio Web UI
└── README.md              # Step-by-step guide
```

Files generated as you run the pipeline:

```text
corpus.txt                 # Cleaned multilingual training corpus
vocab.json                 # Trained BPE vocabulary
merges.txt                 # Trained BPE merge rules
tokenizer.json             # Full fast tokenizer bundle
tokenizer_meta.json        # Special-token ID summary
mishra_neo_model.pt        # Latest saved checkpoint
mishra_neo_best.pt         # Best validation-loss checkpoint
logs/data_collector.log    # Source selection & fallback logs
logs/training_log.csv      # Step-by-step train/val loss, perplexity, LR
```

---

## Step-by-Step Guide

### 0. Install Dependencies

```bash
cd mishra_neo
pip install -r requirements.txt
```

> **Tip (Google Colab / Kaggle):** PyTorch is usually pre-installed with CUDA. Verify your GPU with:
> ```bash
> python3 -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
> ```

---

### 1. Data Collection (`data_collector.py`)

Runs a strict **3-tier priority fallback** across general knowledge, coding, science, Hinglish, and Hindi topics and saves clean, deduplicated text to `corpus.txt`:

1. **Priority 1 — SearXNG** (local or public JSON API instances)
2. **Priority 2 — DuckDuckGo** (`duckduckgo-search` / `DDGS`, no API key required)
3. **Priority 3 — Wikipedia** (`wikipedia-api` + MediaWiki search / REST fallback)

Every query logs which source was used (and any fallback reason) to both the terminal and `logs/data_collector.log`.

```bash
# Default run (uses SearXNG list in config.json -> DuckDuckGo -> Wikipedia)
python3 data_collector.py

# Include the built-in English/Hinglish/Hindi conversational seed samples
python3 data_collector.py --include-seed

# Use your own local SearXNG instance (highest priority)
python3 data_collector.py --searxng-url http://localhost:8080 --include-seed

# Append custom queries from a text file (one query per line)
python3 data_collector.py --queries-file my_queries.txt --append

# Quick smoke test (first 5 queries only)
python3 data_collector.py --max-queries 5 --include-seed
```

---

### 2. Custom Tokenizer Training (`train_tokenizer.py`)

Trains a **Byte-Level BPE** tokenizer from scratch on `corpus.txt` (zero `<|unk|>` tokens on Devanagari, Hinglish, English, or code) and saves `vocab.json`, `merges.txt`, and `tokenizer.json`.

```bash
python3 train_tokenizer.py

# Optional overrides
python3 train_tokenizer.py --corpus corpus.txt --vocab-size 16384 --min-frequency 2
```

The script automatically prints a round-trip encode/decode sanity check across English, Hinglish, Hindi, Python code, and chat tags.

---

### 3. Verify Model Architecture (Optional)

Print the exact parameter count and run a dummy forward pass before training:

```bash
python3 model.py
```

#### Scaling Presets (`config.json` -> `"model"`)

| Variant | `dim` | `n_layers` | `n_heads` | `n_kv_heads` | `intermediate_size` | `vocab_size` | Exact Params (tied) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Lightweight (~51M) | 512 | 12 | 8 | 4 | 1792 | 16384 | 50.87M |
| **Default (~88M)** | **768** | **12** | **12** | **4** | **2048** | **16384** | **88.10M** |
| Large (~123M) | 768 | 16 | 12 | 4 | 2304 | 16384 | 122.71M |

---

### 4. Model Training (`train.py`)

Trains Mishra Neo using automatic mixed precision (`fp16` + `GradScaler` on T4, `bf16` on A100/L4), gradient accumulation, cosine LR decay with linear warmup, validation perplexity tracking, and checkpointing.

```bash
# Default training from config.json
python3 train.py

# Example optimized for Kaggle / Colab T4 (16 GB VRAM)
python3 train.py --precision fp16 --batch-size 8 --grad-accum 4 --epochs 3

# Low-VRAM option (enables gradient checkpointing)
python3 train.py --batch-size 4 --grad-accum 8 --gradient-checkpointing

# Quick test run (50 steps)
python3 train.py --max-steps 50

# Resume from a saved checkpoint
python3 train.py --resume mishra_neo_model.pt --epochs 5
```

Outputs:
- `mishra_neo_model.pt` — latest checkpoint (weights, optimizer, scaler, config, step, epoch)
- `mishra_neo_best.pt` — lowest validation-loss checkpoint
- `logs/training_log.csv` — metrics log for plotting loss curves

---

### 5. Inference & Chat (`chat.py`)

#### Interactive CLI Chat

```bash
python3 chat.py

# Use the best validation checkpoint
python3 chat.py --checkpoint mishra_neo_best.pt

# Raw completion mode (helpful for early base checkpoints)
python3 chat.py --raw
```

CLI commands: `/reset`, `/temp 0.8`, `/raw`, `/help`, `/exit`.

#### Gradio Web UI

```bash
# Local web UI (http://localhost:7860)
python3 chat.py --mode gradio

# Shareable public link (ideal for Kaggle / Google Colab notebooks)
python3 chat.py --ui --share
```

---

## Notes & Troubleshooting

- **SearXNG public instances rate-limit JSON APIs:** Many public SearXNG servers disable `format=json` or return HTTP 403/429. `data_collector.py` automatically detects this, temporarily skips failing instances, and falls back to **DuckDuckGo**, then **Wikipedia**. For best Tier-1 throughput, self-host SearXNG locally (`docker run -p 8080:8080 searxng/searxng` with `json` enabled in `settings.yml`).
- **Small initial corpus:** A base LLM trained from scratch needs substantial data (tens to hundreds of MBs) for fluent open-ended conversation. Use `--include-seed` plus custom `--queries-file` lists, or supplement `corpus.txt` with Hugging Face `datasets` (e.g., Wikipedia, Cosmopedia, or Hindi/Hinglish corpora) to scale up quality.
