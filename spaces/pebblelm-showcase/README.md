---
title: PebbleLM Playground
emoji: 🪨
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
short_description: Chat with Pebble 1.0 in your browser
startup_duration_timeout: 1h
pinned: true
---

# PebbleLM Playground

Try **Pebble** directly in your browser.

This Space uses Hugging Face ZeroGPU and the upstream Transformers checkpoint for Qwen2.5-1.5B-Instruct, the model underlying the published Pebble 1.0 GGUF distribution.

## Important model distinction

The [okyanus-11/PebbleLM model repository](https://huggingface.co/okyanus-11/PebbleLM) publishes a Q4_K_S **GGUF** file. This Space loads the matching upstream [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) Transformers checkpoint in BF16 because the Transformers loader does not load the GGUF directly. The upstream weights are the same model family and checkpoint source, but outputs can differ from the quantized GGUF build.

Pebble 1.0 was not trained from scratch or fine-tuned by Okyanus-11. The Pebble identity and system instructions are part of this demo.

- Model repository: [okyanus-11/PebbleLM](https://huggingface.co/okyanus-11/PebbleLM)
- Source code: [okyanus-11/PebbleLM on GitHub](https://github.com/okyanus-11/PebbleLM)
- Upstream model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

The model is compact and can make mistakes. Do not rely on its answers for high-impact decisions.
