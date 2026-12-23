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
:root {
    color-scheme: dark;
    --pebble-bg: #0b0e13;
    --pebble-panel: #111720;
    --pebble-panel-raised: #151d28;
    --pebble-text: #e7eaf0;
    --pebble-muted: #929baa;
    --pebble-border: #283241;
    --pebble-accent: #7886f5;
}

html,
body {
    min-height: 100%;
    background: var(--pebble-bg) !important;
    color: var(--pebble-text) !important;
}

.gradio-container {
    width: min(100%, 1180px) !important;
    max-width: 1180px !important;
    margin: 0 auto !important;
    padding: 0 clamp(16px, 3.2vw, 42px) 34px !important;
    background: var(--pebble-bg) !important;
    color: var(--pebble-text) !important;
}

.gradio-container,
.gradio-container * {
    scrollbar-color: #3a4658 #111720;
}

.pebble-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 22px;
    padding: 22px 2px 20px;
    margin: 0 0 52px;
    border-bottom: 1px solid #222b37;
}

.pebble-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
}

.pebble-mark {
    position: relative;
    display: grid;
    width: 38px;
    height: 38px;
    flex: 0 0 38px;
    place-items: center;
    border: 1px solid #343d67;
    border-radius: 12px;
    background: #1a2140;
}

.pebble-mark::before {
    content: "";
    width: 15px;
    height: 19px;
    border-radius: 48% 52% 45% 55%;
    background: #9ba5ff;
    box-shadow: 0 0 18px rgba(120, 134, 245, 0.22);
    transform: rotate(37deg);
}

.pebble-brand-name {
    color: #f3f5f9;
    font-size: 17px;
    font-weight: 720;
    letter-spacing: -0.045em;
    line-height: 1.1;
}

.pebble-brand-byline {
    margin-top: 4px;
    color: #818b9a;
    font-size: 10px;
    font-weight: 620;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.pebble-model {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 12px;
    border: 1px solid #293342;
    border-radius: 10px;
    background: #111720;
}

.pebble-model-dot {
    width: 7px;
    height: 7px;
    flex: 0 0 7px;
    border-radius: 50%;
    background: #929cff;
    box-shadow: 0 0 10px rgba(146, 156, 255, 0.35);
}

.pebble-model-label {
    color: #7f8998;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.11em;
    line-height: 1.2;
    text-transform: uppercase;
}

.pebble-model-name {
    margin-top: 3px;
    color: #d7dce5;
    font-size: 11px;
    font-weight: 640;
    line-height: 1.2;
}

.pebble-intro {
    max-width: 760px;
    margin: 0 auto 25px;
    padding: 0 2px;
}

.pebble-intro h1 {
    margin: 0;
    color: #f0f2f7;
    font-size: clamp(28px, 3.4vw, 38px);
    font-weight: 680;
    letter-spacing: -0.055em;
    line-height: 1.17;
}

.pebble-intro p {
    margin: 10px 0 0;
    color: var(--pebble-muted);
    font-size: 14px;
    line-height: 1.65;
}

#pebble-chatbot {
    width: 100% !important;
    overflow: hidden;
    border: 1px solid var(--pebble-border) !important;
    border-radius: 16px !important;
    background: var(--pebble-panel) !important;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.16) !important;
    color: var(--pebble-text) !important;
}

#pebble-chatbot,
#pebble-chatbot > *,
#pebble-chatbot [class*="message"] {
    color: var(--pebble-text);
}

#pebble-input textarea {
    min-height: 58px !important;
    border: 1px solid #303b4b !important;
    border-radius: 13px !important;
    background: #111720 !important;
    color: #edf0f5 !important;
    box-shadow: none !important;
    font-size: 14px !important;
}

#pebble-input textarea::placeholder {
    color: #737e8e !important;
}

#pebble-input textarea:focus {
    border-color: #7886f5 !important;
    box-shadow: 0 0 0 3px rgba(120, 134, 245, 0.12) !important;
}

#pebble-temperature,
#pebble-tokens {
    border: 1px solid #293342 !important;
    border-radius: 12px !important;
    background: #111720 !important;
    color: #e5e9f0 !important;
}

.gradio-container .wrap,
.gradio-container .form,
.gradio-container [data-testid="block"] {
    color: var(--pebble-text);
}

.gradio-container button {
    border-color: #303b4b !important;
    color: #dfe4ed !important;
    transition: background-color 120ms ease, border-color 120ms ease;
}

.gradio-container button:hover {
    border-color: #58658b !important;
    background: #1a2330 !important;
}

.gradio-container button.primary {
    border-color: #6876e8 !important;
    background: #5664d8 !important;
    color: #ffffff !important;
}

.gradio-container button.primary:hover {
    background: #6674e8 !important;
}

.gradio-container label,
.gradio-container .label-wrap,
.gradio-container .prose,
.gradio-container p,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3 {
    color: var(--pebble-text);
}

.gradio-container input,
.gradio-container textarea {
    color: #edf0f5 !important;
}

.gradio-container input[type="number"] {
    background: #0e141c !important;
    border-color: #303b4b !important;
}

.gradio-container .examples,
.gradio-container [class*="examples"] {
    color: #dfe4ed !important;
}

.pebble-footnote {
    padding: 17px 2px 28px;
    color: #778292;
    font-size: 11px;
    line-height: 1.7;
}

.pebble-footnote a {
    color: #9ca7ff;
    text-decoration: none;
}

.pebble-footnote a:hover {
    color: #c0c7ff;
    text-decoration: underline;
}

.gradio-container footer {
    display: none !important;
}

@media (max-width: 640px) {
    .gradio-container {
        padding: 0 12px 24px !important;
    }

    .pebble-topbar {
        margin-bottom: 34px;
        padding: 15px 0 16px;
        gap: 10px;
    }

    .pebble-model {
        gap: 7px;
        padding: 7px 8px;
    }

    .pebble-model-label {
        font-size: 8px;
    }

    .pebble-model-name {
        font-size: 10px;
    }

    .pebble-intro {
        margin-bottom: 18px;
    }

    .pebble-intro h1 {
        font-size: 27px;
    }

    .pebble-intro p {
        font-size: 12px;
    }

    #pebble-chatbot {
        border-radius: 13px !important;
    }
}
"""


with gr.Blocks(title="PebbleLM Playground", fill_width=True) as demo:
    gr.HTML(
        """
        <header class="pebble-topbar">
            <div class="pebble-brand">
                <div class="pebble-mark" aria-hidden="true"></div>
                <div>
                    <div class="pebble-brand-name">Pebble</div>
                    <div class="pebble-brand-byline">Okyanus-11</div>
                </div>
            </div>
            <div class="pebble-model">
                <span class="pebble-model-dot"></span>
                <div>
                    <div class="pebble-model-label">Model</div>
                    <div class="pebble-model-name">Qwen2.5 · 1.5B</div>
                </div>
            </div>
        </header>
        <section class="pebble-intro">
            <h1>What would you like to explore?</h1>
            <p>A compact language model for questions, ideas, and everyday problem-solving.</p>
        </section>
        """
    )

    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(
            height=610,
            label="Conversation",
            elem_id="pebble-chatbot",
        ),
        textbox=gr.Textbox(
            placeholder="Message Pebble…",
            container=False,
            elem_id="pebble-input",
        ),
        title="",
        description="",
        examples=[
            ["Introduce yourself and explain what PebbleLM is.", 0.7, min(256, MAX_TOKENS)],
            ["Explain what a GGUF file is in simple terms.", 0.7, min(256, MAX_TOKENS)],
            ["Give me three practical Python project ideas.", 0.7, min(256, MAX_TOKENS)],
        ],
        examples_label="Suggested prompts",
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

    gr.HTML(
        """
        <div class="pebble-footnote">
            Demo runtime: upstream Qwen2.5-1.5B-Instruct. The published PebbleLM
            repository distributes a Q4_K_S GGUF build.
            <a href="https://huggingface.co/okyanus-11/PebbleLM" target="_blank" rel="noreferrer">Model repository</a>
            ·
            <a href="https://github.com/okyanus-11/PebbleLM" target="_blank" rel="noreferrer">Source code</a>
        </div>
        """
    )

    with gr.Accordion("Model and runtime details", open=False):
        gr.Markdown(
            """
            The [okyanus-11/PebbleLM](https://huggingface.co/okyanus-11/PebbleLM)
            repository contains a Q4_K_S **GGUF** file. This browser demo loads the
            matching upstream [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
            Transformers checkpoint. It uses BF16 on ZeroGPU and float32 if the
            Space falls back to CPU Basic. Outputs can differ from the quantized
            GGUF build.

            The underlying weights were not trained from scratch or fine-tuned by
            Okyanus-11. The Pebble identity and system instructions are part of
            this demo.
            """
        )


demo.queue(default_concurrency_limit=1).launch(
    mcp_server=True,
    theme=gr.themes.Base(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
    ),
    css=PEBBLE_CSS,
)
