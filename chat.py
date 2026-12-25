#!/usr/bin/env python3
"""
Mishra Neo - Inference & Chat Interface (`chat.py`)

Supports two interactive modes:
    1. CLI Mode    : `python chat.py` (or `--mode cli`) — streaming terminal chat
    2. Gradio Mode : `python chat.py --mode gradio` (or `--ui`) — browser web UI

Also supports `--raw` for direct text completion with base pre-trained checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import torch

from model import MishraNeoConfig, MishraNeoModel
from train_tokenizer import load_mishra_tokenizer


# ---------------------------------------------------------------------------
# Model & Tokenizer Loader
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> Dict:
    path = Path(config_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_and_tokenizer(
    checkpoint_path: str = "mishra_neo_model.pt",
    config_path: str = "config.json",
    device_str: str = "auto",
) -> Tuple[MishraNeoModel, object, MishraNeoConfig, torch.device]:
    """Load trained Mishra Neo weights and custom BPE tokenizer."""
    cfg_raw = load_config(config_path)
    train_cfg = cfg_raw.get("training", {})

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_file}. "
            "Run `python train.py` first to create mishra_neo_model.pt."
        )

    device = select_device(device_str)
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and "config" in ckpt:
        model_cfg = MishraNeoConfig.from_dict(ckpt["config"])
    else:
        model_cfg = MishraNeoConfig.from_dict(cfg_raw)

    model = MishraNeoModel(model_cfg).to(device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    tokenizer = load_mishra_tokenizer(
        tokenizer_json_path=train_cfg.get("tokenizer_json_path", "tokenizer.json"),
        vocab_path=train_cfg.get("vocab_path", "vocab.json"),
        merges_path=train_cfg.get("merges_path", "merges.txt"),
    )

    params = model.count_parameters()
    print(f"[Mishra Neo] Loaded weights from : {ckpt_file}")
    print(f"[Mishra Neo] Architecture        : {model_cfg.model_name} ({params['total'] / 1e6:.2f}M params)")
    print(f"[Mishra Neo] Running on device   : {device}")
    return model, tokenizer, model_cfg, device


# ---------------------------------------------------------------------------
# Prompt Formatting & Streaming Generation
# ---------------------------------------------------------------------------

def format_chat_prompt(
    message: str,
    history: List[Tuple[str, str]],
    system_prompt: str = "",
    raw_mode: bool = False,
) -> str:
    """Format conversation history into Mishra Neo chat tokens or raw prompt."""
    if raw_mode:
        return message

    parts: List[str] = []
    if system_prompt.strip():
        parts.append(f"<|system|>\n{system_prompt.strip()}\n<|end|>")

    for user_turn, assistant_turn in history[-6:]:
        if user_turn:
            parts.append(f"<|user|>\n{user_turn.strip()}\n<|end|>")
        if assistant_turn:
            parts.append(f"<|assistant|>\n{assistant_turn.strip()}\n<|end|>")

    parts.append(f"<|user|>\n{message.strip()}\n<|assistant|>\n")
    return "\n".join(parts)


def get_stop_token_ids(tokenizer, model_cfg: MishraNeoConfig) -> List[int]:
    """Gather token IDs that terminate generation cleanly."""
    stops = [model_cfg.eos_token_id]
    for tok in ("<|eos|>", "<|end|>", "<|user|>"):
        tok_id = tokenizer.token_to_id(tok)
        if tok_id is not None and tok_id not in stops:
            stops.append(int(tok_id))
    return stops


def stream_response(
    model: MishraNeoModel,
    tokenizer,
    model_cfg: MishraNeoConfig,
    device: torch.device,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
) -> Generator[str, None, None]:
    """Stream decoded text chunks incrementally using KV-cached decoding."""
    encoded = tokenizer.encode(prompt)
    prompt_ids = [model_cfg.bos_token_id] + encoded.ids
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    stop_ids = get_stop_token_ids(tokenizer, model_cfg)
    generated_ids: List[int] = []
    prev_text = ""

    for next_tok_id in model.generate_stream(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        stop_token_ids=stop_ids,
    ):
        generated_ids.append(next_tok_id)
        # Decoding accumulated IDs avoids broken multi-byte UTF-8 / Devanagari characters
        full_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        delta = full_text[len(prev_text) :]
        if delta:
            prev_text = full_text
            yield delta


# ---------------------------------------------------------------------------
# CLI Chat Interface
# ---------------------------------------------------------------------------

def run_cli_chat(
    model: MishraNeoModel,
    tokenizer,
    model_cfg: MishraNeoConfig,
    device: torch.device,
    gen_cfg: Dict,
    raw_mode: bool = False,
) -> None:
    """Interactive streaming command-line chat loop."""
    max_new_tokens = int(gen_cfg.get("max_new_tokens", 200))
    temperature = float(gen_cfg.get("temperature", 0.7))
    top_k = int(gen_cfg.get("top_k", 50))
    top_p = float(gen_cfg.get("top_p", 0.9))
    repetition_penalty = float(gen_cfg.get("repetition_penalty", 1.15))

    system_prompt = (
        "You are Mishra Neo, a helpful AI assistant fluent in English, Hinglish, and Hindi."
    )
    history: List[Tuple[str, str]] = []

    print("\n" + "=" * 68)
    print("Welcome to Mishra Neo CLI Chat!")
    print(f"Mode: {'RAW COMPLETION' if raw_mode else 'CHAT'} | Type /help for commands, /exit to quit.")
    print("=" * 68 + "\n")

    while True:
        try:
            user_input = input("You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Mishra Neo. Namaste!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/exit", "/quit"):
            print("Goodbye! Namaste!")
            break
        if user_input.lower() == "/reset":
            history.clear()
            print("[Chat history cleared]\n")
            continue
        if user_input.lower() == "/raw":
            raw_mode = not raw_mode
            print(f"[Raw completion mode: {'ON' if raw_mode else 'OFF'}]\n")
            continue
        if user_input.lower().startswith("/temp "):
            try:
                temperature = max(0.0, min(2.0, float(user_input.split(maxsplit=1)[1])))
                print(f"[Temperature set to {temperature:.2f}]\n")
            except ValueError:
                print("[Usage: /temp 0.7]\n")
            continue
        if user_input.lower() == "/help":
            print(
                "Commands:\n"
                "  /reset       Clear conversation history\n"
                "  /temp <val>  Set sampling temperature (0.0 to 2.0)\n"
                "  /raw         Toggle raw completion vs chat prompt format\n"
                "  /exit        Quit the chat\n"
            )
            continue

        prompt = format_chat_prompt(user_input, history, system_prompt=system_prompt, raw_mode=raw_mode)
        print("Mishra Neo > ", end="", flush=True)

        reply_chunks: List[str] = []
        try:
            for chunk in stream_response(
                model,
                tokenizer,
                model_cfg,
                device,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            ):
                print(chunk, end="", flush=True)
                reply_chunks.append(chunk)
        except KeyboardInterrupt:
            print(" [stopped]", end="")

        reply = "".join(reply_chunks).strip()
        print("\n")
        if not raw_mode:
            history.append((user_input, reply))


# ---------------------------------------------------------------------------
# Gradio Web UI
# ---------------------------------------------------------------------------

def run_gradio_ui(
    model: MishraNeoModel,
    tokenizer,
    model_cfg: MishraNeoConfig,
    device: torch.device,
    gen_cfg: Dict,
    share: bool = False,
    port: int = 7860,
    raw_mode: bool = False,
) -> None:
    """Launch a clean Gradio web interface for chatting with Mishra Neo."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Gradio is not installed. Run `pip install gradio` to use --mode gradio."
        ) from exc

    gr_major = int(str(getattr(gr, "__version__", "4.0.0")).split(".")[0])
    use_message_dicts = gr_major >= 6

    def _normalize_history(chat_history: Optional[List]) -> List[Tuple[str, str]]:
        """Handle both tuple pairs (Gradio 4/5) and message dicts (Gradio 5/6)."""
        pairs: List[Tuple[str, str]] = []
        if not chat_history:
            return pairs
        first = chat_history[0]
        if isinstance(first, dict):
            pending_user = ""
            for msg in chat_history:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in content
                    )
                content = str(content)
                if role == "user":
                    pending_user = content
                elif role == "assistant":
                    pairs.append((pending_user, content))
                    pending_user = ""
        else:
            for item in chat_history:
                if len(item) >= 2:
                    pairs.append((str(item[0] or ""), str(item[1] or "")))
        return pairs

    def respond(
        message: str,
        chat_history: List,
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        use_raw: bool,
    ):
        message = (message or "").strip()
        if not message:
            yield "", chat_history
            return

        pairs = _normalize_history(chat_history)
        prompt = format_chat_prompt(message, pairs, system_prompt=system_prompt, raw_mode=use_raw)

        updated_history = list(chat_history or [])
        if use_message_dicts:
            updated_history.append({"role": "user", "content": message})
            updated_history.append({"role": "assistant", "content": ""})
        else:
            updated_history.append((message, ""))

        acc = ""
        for chunk in stream_response(
            model,
            tokenizer,
            model_cfg,
            device,
            prompt=prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
        ):
            acc += chunk
            if use_message_dicts:
                updated_history[-1] = {"role": "assistant", "content": acc}
            else:
                updated_history[-1] = (message, acc)
            yield "", updated_history

    with gr.Blocks(title="Mishra Neo Chat") as demo:
        gr.Markdown(
            f"# Mishra Neo — Custom LLM Chat\n"
            f"Architecture: `{model_cfg.model_name}` | "
            f"Params: **{model.count_parameters()['total'] / 1e6:.2f}M** | "
            f"Device: `{device}` | Languages: English, Hinglish, Hindi"
        )

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=460, label="Conversation")
                msg_box = gr.Textbox(
                    placeholder="Ask anything in English, Hinglish, or Hindi...",
                    label="Your Message",
                    lines=2,
                )
                with gr.Row():
                    send_btn = gr.Button("Send", variant="primary")
                    clear_btn = gr.Button("Clear Chat")

            with gr.Column(scale=1):
                system_box = gr.Textbox(
                    value="You are Mishra Neo, a helpful AI assistant fluent in English, Hinglish, and Hindi.",
                    label="System Prompt",
                    lines=3,
                )
                raw_checkbox = gr.Checkbox(value=raw_mode, label="Raw completion mode")
                max_tokens_slider = gr.Slider(
                    16, min(512, model_cfg.max_seq_len),
                    value=int(gen_cfg.get("max_new_tokens", 200)),
                    step=8,
                    label="Max New Tokens",
                )
                temp_slider = gr.Slider(
                    0.0, 2.0, value=float(gen_cfg.get("temperature", 0.7)), step=0.05, label="Temperature"
                )
                top_k_slider = gr.Slider(
                    0, 200, value=int(gen_cfg.get("top_k", 50)), step=5, label="Top-K"
                )
                top_p_slider = gr.Slider(
                    0.1, 1.0, value=float(gen_cfg.get("top_p", 0.9)), step=0.05, label="Top-P"
                )
                rep_slider = gr.Slider(
                    1.0, 2.0, value=float(gen_cfg.get("repetition_penalty", 1.15)), step=0.05, label="Repetition Penalty"
                )

        inputs = [
            msg_box,
            chatbot,
            system_box,
            max_tokens_slider,
            temp_slider,
            top_k_slider,
            top_p_slider,
            rep_slider,
            raw_checkbox,
        ]
        send_btn.click(respond, inputs=inputs, outputs=[msg_box, chatbot])
        msg_box.submit(respond, inputs=inputs, outputs=[msg_box, chatbot])
        clear_btn.click(lambda: ("", []), outputs=[msg_box, chatbot])

    demo.queue().launch(server_name="0.0.0.0", server_port=port, share=share)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with Mishra Neo (CLI or Gradio Web UI)")
    parser.add_argument("--checkpoint", type=str, default="mishra_neo_model.pt", help="Path to model weights")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--mode", type=str, default="cli", choices=["cli", "gradio"], help="Interface mode")
    parser.add_argument("--ui", action="store_true", help="Shortcut for --mode gradio")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link (Colab/Kaggle)")
    parser.add_argument("--port", type=int, default=7860, help="Port for Gradio server")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, cpu, or mps")
    parser.add_argument("--raw", action="store_true", help="Use raw completion instead of chat prompt template")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    gen_cfg = cfg.get("generation", {})
    mode = "gradio" if args.ui else args.mode

    try:
        model, tokenizer, model_cfg, device = load_model_and_tokenizer(
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            device_str=args.device,
        )
        if mode == "gradio":
            run_gradio_ui(
                model, tokenizer, model_cfg, device, gen_cfg,
                share=args.share, port=args.port, raw_mode=args.raw,
            )
        else:
            run_cli_chat(model, tokenizer, model_cfg, device, gen_cfg, raw_mode=args.raw)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
