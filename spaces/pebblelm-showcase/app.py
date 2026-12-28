"""PebbleLM GGUF quantization playground for Hugging Face Gradio Spaces."""
from __future__ import annotations

import gc
import os
import threading
import traceback
from typing import Any

import gradio as gr
from huggingface_hub import hf_hub_download

MODEL_REPO = "okyanus-11/PebbleLM"
CONTEXT_SIZE = 4096
THREADS = max(1, min(6, os.cpu_count() or 2))

SYSTEM_PROMPT = """You are Pebble, the assistant identity used by the PebbleLM project, maintained by Okyanus-11.
Be helpful, clear, honest, and concise. You are a compact Qwen2.5-1.5B-Instruct model and can make mistakes.
Be transparent about model provenance: Pebble 1.0 is a project distribution name for third-party Qwen2.5-1.5B-Instruct weights. Okyanus-11 maintains the application and tooling; it did not train these weights from scratch or fine-tune them.
Do not claim to have live internet access. If uncertain, say so instead of inventing facts."""

# Keep this list static at app startup. A transient Hub API failure must not
# prevent Gradio from starting. The selected GGUF is checked on first use.
ORDER = ["Q3_K_M", "Q4_K_S", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0"]
FILES = {
    "Q3_K_M": "quantizations/pebble1.0-Q3_K_M.gguf",
    "Q4_K_S": "pebble1.0.gguf",
    "Q5_K_S": "quantizations/pebble1.0-Q5_K_S.gguf",
    "Q5_K_M": "quantizations/pebble1.0-Q5_K_M.gguf",
    "Q6_K": "quantizations/pebble1.0-Q6_K.gguf",
    "Q8_0": "quantizations/pebble1.0-Q8_0.gguf",
}
CHOICES = [(quant, FILES[quant]) for quant in ORDER]
DEFAULT_FILE = FILES["Q4_K_S"]

_MODEL: Any = None
_MODEL_FILE: str | None = None
_MODEL_LOCK = threading.RLock()


def _load_llama_class():
    """Load the native extension lazily so an import error does not hide the UI."""
    try:
        from llama_cpp import Llama
    except Exception as exc:
        raise RuntimeError(
            "The CPU llama-cpp-python wheel could not be imported. "
            "Check the Space build/runtime logs for its native-library error."
        ) from exc
    return Llama


def get_model(filename: str):
    global _MODEL, _MODEL_FILE
    if filename not in {value for _, value in CHOICES}:
        raise ValueError("That quantization is not part of this release.")

    with _MODEL_LOCK:
        if _MODEL is not None and _MODEL_FILE == filename:
            return _MODEL

        if _MODEL is not None:
            old_model = _MODEL
            _MODEL = None
            _MODEL_FILE = None
            del old_model
            gc.collect()

        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=filename,
            repo_type="model",
        )
        Llama = _load_llama_class()
        model = Llama(
            model_path=model_path,
            n_ctx=CONTEXT_SIZE,
            n_threads=THREADS,
            n_batch=256,
            n_gpu_layers=0,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )
        _MODEL = model
        _MODEL_FILE = filename
        return _MODEL


def _clean_history(history: Any) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    if not isinstance(history, list):
        return clean
    for item in history[-24:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            clean.append({"role": role, "content": content})
    return clean


def chat(message: str, history: Any, model_file: str, temperature: float, max_new_tokens: float):
    clean_message = message.strip() if isinstance(message, str) else ""
    current_history = _clean_history(history)
    if not clean_message:
        return "", history if isinstance(history, list) else []

    try:
        model = get_model(model_file or DEFAULT_FILE)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *current_history]
        messages.append({"role": "user", "content": clean_message})
        result = model.create_chat_completion(
            messages=messages,
            temperature=max(0.1, min(1.5, float(temperature))),
            top_p=0.9,
            repeat_penalty=1.1,
            max_tokens=max(32, min(512, int(max_new_tokens))),
        )
        answer = result["choices"][0]["message"].get("content") or ""
        answer = answer.strip() or "(The model returned an empty response.)"
    except Exception as exc:
        print(f"PebbleLM inference error: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        answer = (
            "I couldn't load or run this quantization. The Space logs contain the technical error. "
            "Try another variant or retry after the download completes."
        )

    return "", current_history + [
        {"role": "user", "content": clean_message},
        {"role": "assistant", "content": answer},
    ]


CSS = """
:root { color-scheme: dark; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; background: #0b0e13 !important; color: #e9edf5 !important; }
body, .gradio-container { background: #0b0e13 !important; }
#pebble-header { border-bottom: 1px solid #263142; padding: 22px 4px 18px; margin-bottom: 22px; }
#pebble-header h1 { color: #f0f3fa; font-size: 30px; letter-spacing: -1.2px; margin: 0; }
#pebble-header p { color: #8f9bad; margin: 7px 0 0; }
#pebble-panel { border: 1px solid #263142; border-radius: 14px; background: #111720; padding: 16px; }
#pebble-chat { border: 1px solid #263142; border-radius: 12px; background: #0e141d; }
#pebble-message textarea { background: #0e141d !important; color: #edf1f8 !important; border-color: #344256 !important; }
#pebble-send { background: #6574e8 !important; border: 1px solid #7d89f1 !important; color: white !important; }
#pebble-note { color: #8995a6; font-size: 12px; line-height: 1.6; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="PebbleLM Quantization Playground",
    css=CSS,
    theme=gr.themes.Soft(),
) as demo:
    gr.HTML(
        """<header id="pebble-header">
        <h1>🪨 PebbleLM Quantization Playground</h1>
        <p>Try the same Qwen2.5-1.5B-Instruct weights at six GGUF quantization levels.</p>
        </header>"""
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=420):
            chatbot = gr.Chatbot(type="messages", height=560, show_label=False, elem_id="pebble-chat")
            with gr.Row():
                message = gr.Textbox(
                    placeholder="Message Pebble…",
                    lines=1,
                    max_lines=5,
                    show_label=False,
                    container=False,
                    scale=8,
                    elem_id="pebble-message",
                )
                send = gr.Button("Send ↑", variant="primary", scale=1, elem_id="pebble-send")
            gr.Markdown("Press Enter to send · Shift + Enter for a new line")
        with gr.Column(scale=1, min_width=260, elem_id="pebble-panel"):
            model_choice = gr.Dropdown(
                choices=CHOICES,
                value=DEFAULT_FILE,
                label="GGUF quantization",
                interactive=True,
            )
            temperature = gr.Slider(0.1, 1.5, value=0.7, step=0.1, label="Temperature")
            max_tokens = gr.Slider(32, 512, value=256, step=32, label="Maximum new tokens")
            clear = gr.Button("Clear conversation", variant="secondary")
            gr.Markdown(
                "**Available variants**\n\n"
                "Q3_K_M · Q4_K_S · Q5_K_S · Q5_K_M · Q6_K · Q8_0\n\n"
                "The selected GGUF is downloaded on first use. Only one variant is loaded in memory at a time. "
                "Larger quantizations generally require more memory.\n\n"
                "[Model card and files](https://huggingface.co/okyanus-11/PebbleLM) · "
                "[Source code](https://github.com/okyanus-11/PebbleLM)",
                elem_id="pebble-note",
            )

    chat_inputs = [message, chatbot, model_choice, temperature, max_tokens]
    chat_outputs = [message, chatbot]
    message.submit(chat, inputs=chat_inputs, outputs=chat_outputs, show_progress="minimal")
    send.click(chat, inputs=chat_inputs, outputs=chat_outputs, show_progress="minimal")
    clear.click(lambda: ("", []), inputs=None, outputs=[message, chatbot], queue=False)


demo.queue(default_concurrency_limit=1).launch()
