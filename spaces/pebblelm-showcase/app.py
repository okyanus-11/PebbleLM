"""ZeroGPU browser playground for Pebble 1.0."""

# Must be imported before torch / transformers so ZeroGPU can patch CUDA.
import spaces

import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat_utils import build_messages


# The public PebbleLM repository currently distributes a GGUF quantization.
# Transformers cannot load that GGUF directly, so this demo uses the matching
# upstream Transformers checkpoint and labels that distinction in the UI.
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_PROMPT = """You are Pebble, the assistant identity used by the PebbleLM project,
maintained by Okyanus-11. Be helpful, clear, honest, and concise.

Be transparent about your identity and model provenance. The published Pebble
1.0 file is a Q4_K_S GGUF distribution of Qwen2.5-1.5B-Instruct. It was not
trained from scratch or fine-tuned by Okyanus-11. Do not claim to be a different
company's model, a frontier model, or an independently trained model. If asked
about provenance, explain it accurately.

You are a compact model. If you are uncertain, say so rather than inventing
facts. Do not claim to have internet access or live information."""


# ZeroGPU requires eager module-scope loading and placement on the literal
# "cuda" device. The runtime packs the weights and streams them into the
# allocated GPU worker when respond() is called.
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
MODEL = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
).to("cuda").eval()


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
        return_dict=True,
    )
    input_ids = inputs["input_ids"].to("cuda")
    attention_mask = inputs["attention_mask"].to("cuda")

    token_limit = max(64, min(512, int(max_new_tokens)))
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


with gr.Blocks(theme=gr.themes.Soft(), title="PebbleLM Playground") as demo:
    gr.Markdown(
        """
        # 🪨 PebbleLM Playground

        Chat with **Pebble** in your browser, powered by the Qwen2.5-1.5B
        weights used for the Pebble 1.0 release.
        """
    )

    gr.ChatInterface(
        fn=respond,
        type="messages",
        chatbot=gr.Chatbot(height=520, type="messages"),
        textbox=gr.Textbox(
            placeholder="Send a message to Pebble…",
            container=False,
        ),
        title="Chat with Pebble",
        description="A compact 1.5B model. Answers may be imperfect.",
        examples=[
            "Introduce yourself and explain what PebbleLM is.",
            "Explain what a GGUF file is in simple terms.",
            "Give me three practical Python project ideas.",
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
                maximum=512,
                value=256,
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
        Transformers checkpoint in BF16 on Hugging Face ZeroGPU because the
        Transformers loader does not load the published GGUF directly. The
        underlying upstream model is the same, but outputs can differ from the
        quantized GGUF build.

        The underlying weights were not trained from scratch or fine-tuned by
        Okyanus-11. See the [PebbleLM source code](https://github.com/okyanus-11/PebbleLM).
        """
    )


demo.queue(default_concurrency_limit=1).launch(mcp_server=True)
