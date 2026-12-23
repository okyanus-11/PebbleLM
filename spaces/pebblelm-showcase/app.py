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
    --pebble-bg: #f6f7f9;
    --pebble-panel: #ffffff;
    --pebble-text: #20242c;
    --pebble-muted: #707887;
    --pebble-border: #e6e8ed;
    --pebble-accent: #4657c8;
}

body,
.gradio-container {
    background: var(--pebble-bg) !important;
}

.gradio-container {
    width: min(100% - 36px, 940px) !important;
    max-width: 940px !important;
    margin: 0 auto !important;
    padding-top: 12px !important;
    color: var(--pebble-text);
}

.pebble-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    padding: 17px 2px 20px;
    margin: 0 0 30px;
    border-bottom: 1px solid var(--pebble-border);
}

.pebble-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    min-width: 0;
}

.pebble-mark {
    position: relative;
    display: grid;
    width: 37px;
    height: 37px;
    flex: 0 0 37px;
    place-items: center;
    overflow: hidden;
    border: 1px solid #dfe3f4;
    border-radius: 12px;
    background: #eef0fb;
}

.pebble-mark::before {
    content: "";
    width: 15px;
    height: 19px;
    border-radius: 48% 52% 45% 55%;
    background: #4657c8;
    transform: rotate(37deg);
}

.pebble-brand-name {
    color: #222631;
    font-size: 17px;
    font-weight: 730;
    letter-spacing: -0.045em;
    line-height: 1.1;
}

.pebble-brand-byline {
    margin-top: 4px;
    color: var(--pebble-muted);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.075em;
    text-transform: uppercase;
}

.pebble-model {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 11px;
    border: 1px solid var(--pebble-border);
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.72);
}

.pebble-model-dot {
    width: 7px;
    height: 7px;
    flex: 0 0 7px;
    border-radius: 50%;
    background: var(--pebble-accent);
}

.pebble-model-label {
    color: #858c99;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.105em;
    line-height: 1.2;
    text-transform: uppercase;
}

.pebble-model-name {
    margin-top: 3px;
    color: #343a46;
    font-size: 11px;
    font-weight: 650;
    line-height: 1.2;
}

.pebble-intro {
    margin: 0 0 18px;
    padding: 0 2px;
}

.pebble-intro h1 {
    margin: 0;
    color: #20242c;
    font-size: clamp(25px, 3.3vw, 32px);
    font-weight: 690;
    letter-spacing: -0.055em;
    line-height: 1.18;
}

.pebble-intro p {
    margin: 8px 0 0;
    color: var(--pebble-muted);
    font-size: 13px;
    line-height: 1.65;
}

#pebble-chatbot {
    overflow: hidden;
    border: 1px solid var(--pebble-border) !important;
    border-radius: 16px !important;
    background: var(--pebble-panel) !important;
    box-shadow: 0 2px 8px rgba(25, 34, 55, 0.035) !important;
}

#pebble-input textarea {
    min-height: 56px !important;
    border: 1px solid #dfe3ea !important;
    border-radius: 13px !important;
    background: #ffffff !important;
    box-shadow: 0 2px 5px rgba(25, 34, 55, 0.025) !important;
    font-size: 14px !important;
}

#pebble-input textarea:focus {
    border-color: #9ca8ec !important;
    box-shadow: 0 0 0 3px rgba(70, 87, 200, 0.09) !important;
}

#pebble-temperature,
#pebble-tokens {
    border: 1px solid var(--pebble-border) !important;
    border-radius: 12px !important;
    background: #ffffff !important;
}

.gradio-container button.primary {
    border-radius: 11px !important;
    background: var(--pebble-accent) !important;
}

.gradio-container button {
    transition: border-color 120ms ease, background-color 120ms ease;
}

.gradio-container button:hover {
    border-color: #c8cde2;
}

.pebble-footnote {
    padding: 15px 2px 28px;
    color: #858c99;
    font-size: 11px;
    line-height: 1.65;
}

.pebble-footnote a {
    color: #5665c8;
    text-decoration: none;
}

.pebble-footnote a:hover {
    text-decoration: underline;
}

@media (max-width: 600px) {
    .gradio-container {
        width: min(100% - 22px, 940px) !important;
        padding-top: 4px !important;
    }

    .pebble-topbar {
        margin-bottom: 23px;
        padding: 13px 0 16px;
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

    .pebble-intro p {
        font-size: 12px;
    }

    #pebble-chatbot {
        border-radius: 13px !important;
    }
}
"""


with gr.Blocks(title="PebbleLM Playground") as demo:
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
                    <div class="pebble-model-label">Running checkpoint</div>
                    <div class="pebble-model-name">Qwen2.5 · 1.5B</div>
                </div>
            </div>
        </header>
        <section class="pebble-intro">
            <h1>What would you like to explore?</h1>
            <p>Ask a question, work through an idea, or start with one of the suggested prompts.</p>
        </section>
        """
    )

    gr.ChatInterface(
        fn=respond,
        chatbot=gr.Chatbot(height=570, elem_id="pebble-chatbot"),
        textbox=gr.Textbox(
            placeholder="Message Pebble…",
            container=False,
            elem_id="pebble-input",
        ),
        title="Conversation",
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
            This playground uses the upstream Qwen2.5-1.5B-Instruct checkpoint.
            The published PebbleLM repository distributes a Q4_K_S GGUF build.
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
    theme=gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        radius_size="lg",
        spacing_size="md",
    ),
    css=PEBBLE_CSS,
)
