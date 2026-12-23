import os
from functools import lru_cache

import gradio as gr
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

MODEL_REPO = "okyanus-11/PebbleLM"
MODEL_FILE = "pebble1.0.gguf"
SYSTEM_PROMPT = (
    "You are Pebble, the assistant distributed by the PebbleLM project. "
    "Be helpful, clear, and honest. If you do not know something, say so. "
    "Do not claim that PebbleLM trained the published weights: this release "
    "uses a Q4_K_S quantization of Qwen2.5-1.5B-Instruct."
)


@lru_cache(maxsize=1)
def load_model() -> Llama:
    model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
    cpu_count = os.cpu_count() or 2
    return Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=max(1, min(cpu_count, 4)),
        n_batch=128,
        n_gpu_layers=0,
        verbose=False,
    )


def respond(message: str, history: list[dict] | None):
    if not message or not message.strip():
        return "Enter a message to start chatting."

    try:
        model = load_model()
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for item in (history or [])[-8:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": message.strip()})

        result = model.create_chat_completion(
            messages=messages,
            max_tokens=256,
            temperature=0.7,
            top_p=0.9,
            repeat_penalty=1.1,
        )
        return result["choices"][0]["message"]["content"].strip()
    except Exception:
        raise gr.Error(
            "Pebble could not start or generate a response. The Space may still "
            "be downloading the model or building its CPU runtime. Check the "
            "Space Logs tab and try again shortly."
        )


with gr.Blocks(title="PebbleLM Playground", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🪨 PebbleLM Playground
        Try Pebble 1.0 in your browser.

        **A hosted demonstration:** your prompts are processed on this Space's
        server. For private, offline inference, use the
        [local PebbleLM application](https://github.com/okyanus-11/PebbleLM).

        The published weights are a Q4_K_S quantization of
        Qwen2.5-1.5B-Instruct, not a model trained from scratch by Okyanus-11.
        """
    )
    gr.ChatInterface(
        fn=respond,
        type="messages",
        title="Chat with Pebble",
        description="CPU inference · 2,048-token context · up to 256 new tokens",
        examples=[
            "Explain how a computer CPU executes an instruction.",
            "Write a short Python function that checks whether a number is prime.",
            "What is the difference between RAM and storage?",
            "Explain photosynthesis in three clear steps.",
        ],
        save_history=False,
    )
    gr.Markdown(
        """
        ---
        [Model card](https://huggingface.co/okyanus-11/PebbleLM) ·
        [Source code](https://github.com/okyanus-11/PebbleLM) ·
        [Evaluation dataset](https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval)

        Do not submit passwords, private messages, or sensitive personal data.
        """
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch()
