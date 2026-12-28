---
title: PebbleLM Quantization Playground
emoji: 🪨
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.34.0
suggested_hardware: cpu-basic
python_version: "3.12"
app_file: app.py
short_description: Compare six PebbleLM GGUF quantizations in your browser
startup_duration_timeout: 1h
pinned: true
---

# PebbleLM Quantization Playground

Select and chat with six GGUF variants of the same Qwen2.5-1.5B-Instruct checkpoint: **Q3_K_M, Q4_K_S, Q5_K_S, Q5_K_M, Q6_K, and Q8_0**.

The selected model is downloaded from [okyanus-11/PebbleLM](https://huggingface.co/okyanus-11/PebbleLM) on first use. Only one GGUF is loaded in memory at a time. Inference runs on CPU; larger quantizations generally require more memory.

## Build and runtime design

- Uses the pinned upstream `llama-cpp-python 0.3.38` manylinux CPU wheel. The Space does not compile llama.cpp from source during its build.
- Uses Gradio 6.34.0 supplied by the Space SDK version.
- Does not load the model during Space startup; the model is loaded only after the first message.
- Does not call the Hub repository listing API during startup, so a transient metadata API issue cannot prevent the UI from starting.
- Downloads only the selected GGUF when a visitor first uses that quantization.

## Provenance

Pebble 1.0 is a project distribution name for Qwen2.5-1.5B-Instruct. The upstream weights were developed by the Qwen team at Alibaba Cloud. Okyanus-11 maintains the PebbleLM application and tooling; it did not train these model weights from scratch or fine-tune them. See the [model card](https://huggingface.co/okyanus-11/PebbleLM) and [source repository](https://github.com/okyanus-11/PebbleLM) for attribution and license details.
