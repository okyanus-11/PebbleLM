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


def submit_message(
    message: str,
    history: list[dict] | None,
    temperature: float,
    max_new_tokens: float,
) -> tuple[str, list[dict]]:
    """Handle a Blocks chat turn while keeping model inference in respond()."""
    clean_message = message.strip() if isinstance(message, str) else ""
    current_history = history if isinstance(history, list) else []

    if not clean_message:
        return "", current_history

    answer = respond(
        clean_message,
        current_history,
        temperature,
        max_new_tokens,
    )
    updated_history = current_history + [
        {"role": "user", "content": clean_message},
        {"role": "assistant", "content": answer},
    ]
    return "", updated_history


PEBBLE_CSS = """
:root {
    color-scheme: dark;
    --pebble-bg: #0b0e13;
    --pebble-surface: #111720;
    --pebble-surface-2: #151d28;
    --pebble-border: #252f3d;
    --pebble-text: #e9edf5;
    --pebble-muted: #8c97a8;
    --pebble-accent: #8794ff;
    --pebble-accent-soft: rgba(135, 148, 255, 0.13);
}

html,
body,
#root {
    min-height: 100%;
    background: var(--pebble-bg) !important;
    color: var(--pebble-text) !important;
}

body {
    margin: 0 !important;
}

.gradio-container {
    width: 100% !important;
    max-width: none !important;
    min-height: 100vh !important;
    margin: 0 !important;
    padding: 0 !important;
    background: var(--pebble-bg) !important;
    color: var(--pebble-text) !important;
}

#pebble-app {
    width: min(100%, 1440px) !important;
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 0 34px 30px !important;
    background: var(--pebble-bg) !important;
}

#pebble-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    padding: 21px 0;
    margin: 0 0 34px;
    border-bottom: 1px solid #202936;
}

.pebble-brand {
    display: flex;
    align-items: center;
    gap: 11px;
}

.pebble-symbol {
    width: 36px;
    height: 36px;
    display: grid;
    place-items: center;
    border: 1px solid #343f59;
    border-radius: 11px;
    background: #171f30;
    color: #aab3ff;
    font-size: 19px;
    font-weight: 700;
}

.pebble-brand-name {
    color: #f0f2f7;
    font-size: 16px;
    font-weight: 720;
    letter-spacing: -0.04em;
}

.pebble-brand-subtitle {
    margin-top: 3px;
    color: #788496;
    font-size: 9px;
    font-weight: 650;
    letter-spacing: 0.13em;
    text-transform: uppercase;
}

.pebble-header-meta {
    display: flex;
    align-items: center;
    gap: 9px;
    color: #aab3c1;
    font-size: 11px;
}

.pebble-header-pill {
    padding: 7px 10px;
    border: 1px solid #293444;
    border-radius: 8px;
    background: #111720;
    color: #c9d1df;
    font-weight: 600;
    letter-spacing: 0.015em;
}

.pebble-page-title {
    margin: 0 0 21px;
}

.pebble-page-title h1 {
    margin: 0;
    color: #f1f3f8;
    font-size: clamp(25px, 3vw, 33px);
    font-weight: 670;
    line-height: 1.2;
    letter-spacing: -0.055em;
}

.pebble-page-title p {
    margin: 8px 0 0;
    color: var(--pebble-muted);
    font-size: 13px;
    line-height: 1.6;
}

#pebble-layout {
    display: flex !important;
    align-items: stretch !important;
    gap: 20px !important;
}

#pebble-main {
    flex: 1 1 0 !important;
    min-width: 0 !important;
}

#pebble-sidebar {
    flex: 0 0 292px !important;
    width: 292px !important;
    min-width: 260px !important;
}

.pebble-panel-heading {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 15px 17px;
    border-bottom: 1px solid var(--pebble-border);
}

.pebble-panel-heading strong {
    color: #e9edf5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.pebble-panel-heading span {
    color: #7f8a9a;
    font-size: 10px;
}

#pebble-chatbot {
    width: 100% !important;
    min-width: 0 !important;
    overflow: hidden !important;
    border: 1px solid var(--pebble-border) !important;
    border-radius: 13px !important;
    background: var(--pebble-surface) !important;
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.17) !important;
    color: var(--pebble-text) !important;
}

#pebble-chatbot,
#pebble-chatbot * {
    color: var(--pebble-text);
}

#pebble-chatbot .message,
#pebble-chatbot [data-testid="bot"],
#pebble-chatbot [data-testid="user"] {
    color: var(--pebble-text) !important;
}

#pebble-composer {
    display: flex !important;
    align-items: end !important;
    gap: 10px !important;
    margin-top: 12px;
}

#pebble-message textarea {
    min-height: 54px !important;
    max-height: 170px !important;
    border: 1px solid #303b4b !important;
    border-radius: 12px !important;
    background: #111720 !important;
    color: #eef1f7 !important;
    box-shadow: none !important;
    font-size: 14px !important;
}

#pebble-message textarea::placeholder {
    color: #758195 !important;
}

#pebble-message textarea:focus {
    border-color: #7887f4 !important;
    box-shadow: 0 0 0 3px rgba(120, 135, 244, 0.12) !important;
}

#pebble-send {
    min-width: 104px !important;
    height: 54px !important;
    border: 1px solid #7481eb !important;
    border-radius: 12px !important;
    background: #5e6bdc !important;
    color: white !important;
    font-weight: 650 !important;
}

#pebble-send:hover {
    background: #6c79e8 !important;
}

#pebble-clear {
    border: 1px solid #2a3442 !important;
    border-radius: 8px !important;
    background: #151d28 !important;
    color: #aeb8c8 !important;
    font-size: 11px !important;
}

#pebble-sidebar .pebble-side-card {
    padding: 17px;
    border: 1px solid var(--pebble-border);
    border-radius: 13px;
    background: var(--pebble-surface);
}

.pebble-side-title {
    margin: 0 0 4px;
    color: #e9edf5;
    font-size: 12px;
    font-weight: 700;
}

.pebble-side-description {
    margin: 0 0 15px;
    color: #8591a2;
    font-size: 11px;
    line-height: 1.55;
}

.pebble-runtime-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 0;
    border-top: 1px solid #252f3d;
    color: #8995a6;
    font-size: 10px;
}

.pebble-runtime-row strong {
    color: #d5dbe6;
    font-size: 10px;
    font-weight: 620;
}

#pebble-sidebar label {
    color: #d8deea !important;
    font-size: 11px !important;
}

#pebble-sidebar input[type="number"] {
    background: #0c1118 !important;
    border-color: #303b4b !important;
    color: #e9edf5 !important;
}

#pebble-sidebar button {
    width: 100%;
    justify-content: flex-start !important;
    margin-top: 7px;
    border: 1px solid #2a3544 !important;
    border-radius: 9px !important;
    background: #151d28 !important;
    color: #d1d8e4 !important;
    text-align: left !important;
    font-size: 11px !important;
    white-space: normal !important;
}

#pebble-sidebar button:hover {
    border-color: #6572ca !important;
    background: #1c2635 !important;
}

.pebble-hint {
    margin: 9px 1px 0;
    color: #758195;
    font-size: 10px;
    line-height: 1.55;
}

.pebble-footer {
    padding: 20px 2px 0;
    color: #778294;
    font-size: 10px;
    line-height: 1.65;
}

.pebble-footer a {
    color: #9ba7ff;
    text-decoration: none;
}

.pebble-footer a:hover {
    text-decoration: underline;
}

#pebble-sidebar .gradio-slider {
    margin-bottom: 15px;
}

.gradio-container button {
    transition: background-color 120ms ease, border-color 120ms ease;
}

.gradio-container footer {
    display: none !important;
}

@media (max-width: 900px) {
    #pebble-app {
        padding: 0 18px 24px !important;
    }

    #pebble-layout {
        flex-direction: column !important;
    }

    #pebble-sidebar {
        flex: 1 1 auto !important;
        width: 100% !important;
        min-width: 0 !important;
    }
}

@media (max-width: 560px) {
    #pebble-app {
        padding: 0 11px 20px !important;
    }

    #pebble-topbar {
        margin-bottom: 24px;
        padding: 15px 0;
    }

    .pebble-header-meta {
        gap: 5px;
    }

    .pebble-header-pill {
        padding: 6px 7px;
        font-size: 9px;
    }

    #pebble-send {
        min-width: 76px !important;
        padding: 0 10px !important;
    }

    #pebble-chatbot {
        border-radius: 10px !important;
    }
}
"""


with gr.Blocks(title="PebbleLM Playground", fill_width=True, fill_height=True) as demo:
    with gr.Column(elem_id="pebble-app"):
        gr.HTML(
            f"""
            <header id="pebble-topbar">
                <div class="pebble-brand">
                    <div class="pebble-symbol" aria-hidden="true">p</div>
                    <div>
                        <div class="pebble-brand-name">Pebble</div>
                        <div class="pebble-brand-subtitle">Okyanus-11 · Playground</div>
                    </div>
                </div>
                <div class="pebble-header-meta">
                    <span class="pebble-header-pill">Qwen2.5 · 1.5B</span>
                    <span class="pebble-header-pill">{DEVICE.upper()} · {"BF16" if DEVICE == "cuda" else "FP32"}</span>
                </div>
            </header>
            <section class="pebble-page-title">
                <h1>Your workspace</h1>
                <p>A focused place to ask questions, explore ideas, and get things done.</p>
            </section>
            """
        )

        with gr.Row(elem_id="pebble-layout", equal_height=True):
            with gr.Column(scale=4, min_width=500, elem_id="pebble-main"):
                with gr.Row(elem_id="pebble-chat-heading"):
                    gr.HTML(
                        """
                        <div class="pebble-panel-heading">
                            <strong>Conversation</strong>
                            <span>Responses may take a moment</span>
                        </div>
                        """
                    )
                    clear_button = gr.Button(
                        "Clear chat",
                        size="sm",
                        variant="secondary",
                        elem_id="pebble-clear",
                    )

                chatbot = gr.Chatbot(
                    height=590,
                    show_label=False,
                    layout="panel",
                    placeholder=(
                        "<div style='max-width:420px;margin:auto;text-align:center;'>"
                        "<div style='font-size:26px;margin-bottom:12px;color:#9ba7ff;'>◈</div>"
                        "<div style='font-size:17px;font-weight:650;color:#e9edf5;margin-bottom:7px;'>Start a conversation</div>"
                        "<div style='font-size:12px;line-height:1.7;color:#8793a4;'>"
                        "Ask Pebble a question or choose a prompt from the sidebar."
                        "</div></div>"
                    ),
                    elem_id="pebble-chatbot",
                )

                with gr.Row(elem_id="pebble-composer"):
                    message_box = gr.Textbox(
                        placeholder="Message Pebble…",
                        lines=1,
                        max_lines=5,
                        show_label=False,
                        container=False,
                        scale=8,
                        elem_id="pebble-message",
                    )
                    send_button = gr.Button(
                        "Send  ↑",
                        variant="primary",
                        scale=1,
                        elem_id="pebble-send",
                    )

                gr.HTML(
                    "<div class='pebble-hint'>Press Enter to send · Shift + Enter for a new line</div>"
                )

            with gr.Column(scale=1, min_width=260, elem_id="pebble-sidebar"):
                with gr.Column(elem_classes=["pebble-side-card"]):
                    gr.HTML(
                        f"""
                        <div class="pebble-side-title">Generation settings</div>
                        <p class="pebble-side-description">
                            Adjust how Pebble responds.
                        </p>
                        """
                    )
                    temperature = gr.Slider(
                        minimum=0.1,
                        maximum=1.5,
                        value=0.7,
                        step=0.1,
                        label="Temperature",
                    )
                    max_new_tokens = gr.Slider(
                        minimum=64,
                        maximum=MAX_TOKENS,
                        value=min(256, MAX_TOKENS),
                        step=32,
                        label="Maximum new tokens",
                    )

                with gr.Column(elem_classes=["pebble-side-card"]):
                    gr.HTML(
                        """
                        <div class="pebble-side-title">Try a prompt</div>
                        <p class="pebble-side-description">
                            Start with one of these examples.
                        </p>
                        """
                    )
                    prompt_intro = gr.Button(
                        "Introduce PebbleLM",
                        variant="secondary",
                    )
                    prompt_gguf = gr.Button(
                        "Explain GGUF",
                        variant="secondary",
                    )
                    prompt_python = gr.Button(
                        "Suggest Python projects",
                        variant="secondary",
                    )

                with gr.Column(elem_classes=["pebble-side-card"]):
                    gr.HTML(
                        f"""
                        <div class="pebble-side-title">Model information</div>
                        <p class="pebble-side-description">
                            This demo runs the upstream Qwen2.5-1.5B-Instruct checkpoint.
                        </p>
                        <div class="pebble-runtime-row">
                            <span>Device</span><strong>{DEVICE.upper()}</strong>
                        </div>
                        <div class="pebble-runtime-row">
                            <span>Precision</span><strong>{"BF16" if DEVICE == "cuda" else "FP32"}</strong>
                        </div>
                        <div class="pebble-runtime-row">
                            <span>Token limit</span><strong>{MAX_TOKENS}</strong>
                        </div>
                        """
                    )

        gr.HTML(
            """
            <footer class="pebble-footer">
                The published PebbleLM repository contains a Q4_K_S GGUF build.
                This browser demo uses the corresponding upstream Transformers checkpoint.
                <a href="https://huggingface.co/okyanus-11/PebbleLM" target="_blank" rel="noreferrer">Model repository</a>
                ·
                <a href="https://github.com/okyanus-11/PebbleLM" target="_blank" rel="noreferrer">Source code</a>
            </footer>
            """
        )

    chat_inputs = [message_box, chatbot, temperature, max_new_tokens]
    chat_outputs = [message_box, chatbot]

    message_box.submit(
        submit_message,
        inputs=chat_inputs,
        outputs=chat_outputs,
        show_progress="minimal",
    )
    send_button.click(
        submit_message,
        inputs=chat_inputs,
        outputs=chat_outputs,
        show_progress="minimal",
    )
    clear_button.click(
        lambda: ([], ""),
        inputs=None,
        outputs=[chatbot, message_box],
        queue=False,
    )
    prompt_intro.click(
        lambda: "Introduce yourself and explain what PebbleLM is.",
        inputs=None,
        outputs=message_box,
        queue=False,
    )
    prompt_gguf.click(
        lambda: "Explain what a GGUF file is in simple terms.",
        inputs=None,
        outputs=message_box,
        queue=False,
    )
    prompt_python.click(
        lambda: "Give me three practical Python project ideas.",
        inputs=None,
        outputs=message_box,
        queue=False,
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