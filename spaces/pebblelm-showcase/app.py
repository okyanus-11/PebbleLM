"""PebbleLM browser playground for Hugging Face ZeroGPU or CPU Basic."""

# Import spaces before torch / transformers so ZeroGPU can patch CUDA.
import spaces

import os
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat_utils import build_messages


# The public PebbleLM repository distributes a Q4_K_S GGUF. Transformers
# cannot load that GGUF directly, so this demo uses the matching upstream
# Transformers checkpoint and labels that distinction in the UI.
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
MAX_TOKENS = 512 if DEVICE == "cuda" else 192

torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

SYSTEM_PROMPT = """You are Pebble, the assistant identity used by the PebbleLM project,
maintained by Okyanus-11. Be helpful, clear, honest, and concise.

Be transparent about your identity and model provenance. The published Pebble
1.0 file is a Q4_K_S GGUF distribution of Qwen2.5-1.5B-Instruct. It was not
trained from scratch or fine-tuned by Okyanus-11. Do not claim to be a different
company's model, a frontier model, or an independently trained model. If asked
about provenance, explain it accurately.

You are a compact model. If you are uncertain, say so rather than inventing
facts. Do not claim to have internet access or live information."""


# ZeroGPU patches torch.cuda.is_available() to True and handles module-scope
# .to("cuda") placement. On a regular CPU Basic Space, the same app falls back
# to float32 CPU inference.
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
MODEL = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=MODEL_DTYPE,
    attn_implementation="sdpa",
).to(DEVICE).eval()

print(f"PebbleLM Playground loaded {MODEL_ID} on {DEVICE} ({MODEL_DTYPE}).")


@spaces.GPU(duration=60)
def respond(
    message: str,
    history: list[dict],
    temperature: float = 0.7,
    max_new_tokens: float = 256,
) -> str:
    """Generate a reply with Pebble's upstream Qwen2.5-1.5B-Instruct weights."""
    messages = build_messages(history, message, SYSTEM_PROMPT)
    inputs = TOKENIZER.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)

    token_limit = max(64, min(MAX_TOKENS, int(max_new_tokens)))
    temperature = max(0.1, min(1.5, float(temperature)))

    with torch.inference_mode():
        output = MODEL.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=token_limit,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=TOKENIZER.pad_token_id or TOKENIZER.eos_token_id,
            eos_token_id=TOKENIZER.eos_token_id,
        )

    generated_tokens = output[0, input_ids.shape[-1]:]
    return TOKENIZER.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()


with gr.Blocks(title="PebbleLM Playground") as demo:
    gr.Markdown(
        """
        # 🪨 PebbleLM Playground

        Chat with **Pebble** in your browser, powered by the Qwen2.5-1.5B
        weights used for the Pebble 1.0 release.
        """
    )

    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(height=520),
        textbox=gr.Textbox(
            placeholder="Send a message to Pebble…",
            container=False,
        ),
        title="Chat with Pebble",
        description=f"A compact 1.5B model running on {DEVICE.upper()}. Answers may be imperfect.",
        # Each example supplies the prompt plus both additional slider inputs.
        examples=[
            ["Introduce yourself and explain what PebbleLM is.", 0.7, min(256, MAX_TOKENS)],
            ["Explain what a GGUF file is in simple terms.", 0.7, min(256, MAX_TOKENS)],
            ["Give me three practical Python project ideas.", 0.7, min(256, MAX_TOKENS)],
        ],
        additional_inputs=[
            gr.Slider(
                minimum=0.1,
                maximum=1.5,
                value=0.7,
                step=0.1,
                label="Temperature",
            ),
            gr.Slider(
                minimum=64,
                maximum=MAX_TOKENS,
                value=min(256, MAX_TOKENS),
                step=32,
                label="Maximum new tokens",
            ),
        ],
        additional_inputs_accordion="Generation settings",
    )

    gr.Markdown(
        """
        ---
        **Important implementation detail:** the published
        [okyanus-11/PebbleLM](https://huggingface.co/okyanus-11/PebbleLM)
        repository contains a Q4_K_S **GGUF** file. This browser demo loads the
        matching upstream [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
        Transformers checkpoint. It uses BF16 on ZeroGPU and float32 if the
        Space falls back to CPU Basic. The underlying upstream model is the
        same, but outputs can differ from the quantized GGUF build.

        The underlying weights were not trained from scratch or fine-tuned by
        Okyanus-11. See the [PebbleLM source code](https://github.com/okyanus-11/PebbleLM).
        """
    )


demo.queue(default_concurrency_limit=1).launch(
    mcp_server=True,
    theme=gr.themes.Soft(),
)
