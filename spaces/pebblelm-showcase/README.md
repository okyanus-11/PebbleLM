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

Try **Pebble 1.0** directly in your browser.

This demo runs the public \`okyanus-11/PebbleLM\` GGUF file with CPU inference through \`llama-cpp-python\`. The Space uses ZeroGPU-compatible hosting for its free-tier availability, but chat generation itself runs on the CPU and does not request a GPU allocation.

## Model transparency

Pebble 1.0 is the Q4_K_S GGUF quantization of **Qwen2.5-1.5B-Instruct**. It is distributed under the upstream Apache-2.0 license. It is not a model trained from scratch or fine-tuned by Okyanus-11. The Pebble identity and system instructions are part of this demo.

- Model: [okyanus-11/PebbleLM](https://huggingface.co/okyanus-11/PebbleLM)
- Source code: [okyanus-11/PebbleLM on GitHub](https://github.com/okyanus-11/PebbleLM)
- Upstream model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

The model is compact and can make mistakes. Do not rely on its answers for high-impact decisions.
