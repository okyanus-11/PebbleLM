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


PEBBLE_CSS = """
.gradio-container {
    max-width: 1160px !important;
    margin: 0 auto !important;
    background:
        radial-gradient(ellipse at 12% 0%, rgba(59, 130, 246, 0.09), transparent 34%),
        #f5f7fb !important;
}

body {
    background: #f5f7fb !important;
}

.pebble-hero {
    position: relative;
    isolation: isolate;
    overflow: hidden;
    margin: 18px 0 24px;
    padding: clamp(24px, 4vw, 42px);
    border: 1px solid rgba(148, 184, 244, 0.22);
    border-radius: 26px;
    color: #f8fbff;
    background:
        radial-gradient(circle at 88% 18%, rgba(69, 132, 255, 0.25), transparent 27%),
        linear-gradient(118deg, #0b1426 0%, #111f39 56%, #172d50 100%);
    box-shadow: 0 18px 48px rgba(15, 35, 68, 0.16);
}

.pebble-hero::after {
    content: "";
    position: absolute;
    z-index: -1;
    width: 260px;
    height: 260px;
    right: -92px;
    bottom: -170px;
    border: 1px solid rgba(147, 190, 255, 0.18);
    border-radius: 50%;
    box-shadow:
        0 0 0 24px rgba(147, 190, 255, 0.035),
        0 0 0 50px rgba(147, 190, 255, 0.025);
    pointer-events: none;
}

.pebble-hero__top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    flex-wrap: wrap;
}

.pebble-brand {
    display: flex;
    align-items: center;
    gap: 16px;
}

.pebble-mark {
    display: grid;
    width: 58px;
    height: 58px;
    flex: 0 0 58px;
    place-items: center;
    border: 1px solid rgba(191, 219, 254, 0.24);
    border-radius: 19px;
    background: linear-gradient(145deg, rgba(255,255,255,0.16), rgba(255,255,255,0.055));
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.12);
    font-size: 29px;
}

.pebble-eyebrow {
    margin: 0 0 5px;
    color: #a9bddb;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 0.19em;
    text-transform: uppercase;
}

.pebble-title {
    margin: 0;
    color: #f8fbff;
    font-size: clamp(36px, 5vw, 54px);
    font-weight: 800;
    letter-spacing: -0.065em;
    line-height: 0.98;
}

.pebble-title span {
    color: #8bb9ff;
}

.pebble-live {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 9px 13px;
    border: 1px solid rgba(134, 239, 172, 0.2);
    border-radius: 999px;
    background: rgba(22, 101, 72, 0.2);
    color: #c7f9df;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 0.12em;
    white-space: nowrap;
}

.pebble-live__dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #6ee7b7;
    box-shadow: 0 0 12px rgba(110, 231, 183, 0.75);
}

.pebble-copy {
    max-width: 620px;
    margin: 24px 0 22px;
    color: #c2d0e4;
    font-size: clamp(14px, 1.7vw, 16px);
    line-height: 1.75;
}

.pebble-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
}

.pebble-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 9px 12px;
    border: 1px solid rgba(169, 194, 230, 0.17);
    border-radius: 11px;
    background: rgba(255, 255, 255, 0.065);
    color: #dce8f8;
    font-size: 11px;
}

.pebble-chip strong {
    color: #ffffff;
    font-weight: 700;
}

#pebble-chatbot {
    overflow: hidden;
    border: 1px solid #e2e8f0 !important;
    border-radius: 20px !important;
    background: rgba(255, 255, 255, 0.88) !important;
    box-shadow: 0 10px 32px rgba(27, 48, 83, 0.07) !important;
}

#pebble-input textarea {
    border-radius: 14px !important;
}

#pebble-temperature,
#pebble-tokens {
    border: 1px solid #e4eaf2 !important;
    border-radius: 16px !important;
    background: rgba(255, 255, 255, 0.82) !important;
}

.gradio-container button {
    transition: transform 140ms ease, box-shadow 140ms ease;
}

.gradio-container button:hover {
    transform: translateY(-1px);
}

@media (max-width: 640px) {
    .pebble-hero {
        margin-top: 8px;
        padding: 23px 20px;
        border-radius: 21px;
    }

    .pebble-mark {
        width: 50px;
        height: 50px;
        flex-basis: 50px;
        border-radius: 16px;
    }

    .pebble-live {
        margin-top: 2px;
    }

    .pebble-copy {
        margin-top: 19px;
    }

    .pebble-chip {
        font-size: 10px;
    }
}
"""


with gr.Blocks(title="PebbleLM Playground") as demo:
    gr.HTML(
        f"""
        <section class="pebble-hero">
            <div class="pebble-hero__top">
                <div class="pebble-brand">
                    <div class="pebble-mark" aria-hidden="true">🪨</div>
                    <div>
                        <p class="pebble-eyebrow">OKYANUS-11 · MODEL PLAYGROUND</p>
                        <h1 class="pebble-title">pebble<span>.</span></h1>
                    </div>
                </div>
                <div class="pebble-live">
                    <span class="pebble-live__dot"></span>
                    PLAYGROUND ONLINE
                </div>
            </div>
            <p class="pebble-copy">
                A compact language model, ready for curious questions.
                Explore ideas, learn something new, or build your next project.
            </p>
            <div class="pebble-meta">
                <span class="pebble-chip">MODEL <strong>Qwen2.5 · 1.5B</strong></span>
                <span class="pebble-chip">RUNTIME <strong>{DEVICE.upper()} · {"BF16" if DEVICE == "cuda" else "FP32"}</strong></span>
                <span class="pebble-chip">PROJECT <strong>OPEN SOURCE</strong></span>
            </div>
        </section>
        """
    )

    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(height=560, elem_id="pebble-chatbot"),
        textbox=gr.Textbox(
            placeholder="Message Pebble…",
            container=False,
            elem_id="pebble-input",
        ),
        title="Chat with Pebble",
        description="Ask a question, explore an idea, or choose a starter prompt.",
        examples=[
            ["Introduce yourself and explain what PebbleLM is.", 0.7, min(256, MAX_TOKENS)],
            ["Explain what a GGUF file is in simple terms.", 0.7, min(256, MAX_TOKENS)],
            ["Give me three practical Python project ideas.", 0.7, min(256, MAX_TOKENS)],
        ],
        examples_label="Try a starter prompt",
        additional_inputs=[
            gr.Slider(
                minimum=0.1,
                maximum=1.5,
                value=0.7,
                step=0.1,
                label="Temperature",
                elem_id="pebble-temperature",
            ),
            gr.Slider(
                minimum=64,
                maximum=MAX_TOKENS,
                value=min(256, MAX_TOKENS),
                step=32,
                label="Maximum new tokens",
                elem_id="pebble-tokens",
            ),
        ],
        additional_inputs_accordion="Generation settings",
    )

    with gr.Accordion("About this demo", open=False):
        gr.Markdown(
            """
            The published [okyanus-11/PebbleLM](https://huggingface.co/okyanus-11/PebbleLM)
            repository contains a Q4_K_S **GGUF** file. This browser demo loads the
            matching upstream [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
            Transformers checkpoint. It uses BF16 on ZeroGPU and float32 if the
            Space falls back to CPU Basic. Outputs can differ from the quantized
            GGUF build.

            The underlying weights were not trained from scratch or fine-tuned by
            Okyanus-11. The Pebble identity and system instructions are part of
            this demo.

            [View the model repository](https://huggingface.co/okyanus-11/PebbleLM) ·
            [View the source code](https://github.com/okyanus-11/PebbleLM)
            """
        )


demo.queue(default_concurrency_limit=1).launch(
    mcp_server=True,
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="cyan",
        neutral_hue="slate",
        radius_size="lg",
        spacing_size="md",
    ),
    css=PEBBLE_CSS,
)