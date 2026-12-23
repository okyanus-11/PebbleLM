---
title: PebbleLM Playground
emoji: 🪨
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
models:
  - okyanus-11/PebbleLM
---

# PebbleLM Playground

Try the Pebble 1.0 GGUF model in your browser.

**Model provenance:** this demo runs a Q4_K_S quantization of Qwen2.5-1.5B-Instruct. The weights were created by the Qwen team and distributed in GGUF format by bartowski. Okyanus-11 maintains the PebbleLM application and this demo; PebbleLM did not train or fine-tune these weights.

## Important privacy note

This is a hosted demo. Prompts are sent to the Hugging Face Space server for inference; this is not the same as running PebbleLM locally. Do not enter passwords, private messages, personal records, or other sensitive information. The demo does not intentionally save chat history between sessions.

For private, offline use, install the PebbleLM application: https://github.com/okyanus-11/PebbleLM

## Model details

- Model: Qwen2.5-1.5B-Instruct
- Quantization: Q4_K_S
- Runtime: llama.cpp via llama-cpp-python
- Context window: 2,048 tokens in this demo
- Generation limit: 256 tokens per response
- Inference: CPU

## Links

- Model repository: https://huggingface.co/okyanus-11/PebbleLM
- Source code: https://github.com/okyanus-11/PebbleLM
- Evaluation prompt dataset: https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval
