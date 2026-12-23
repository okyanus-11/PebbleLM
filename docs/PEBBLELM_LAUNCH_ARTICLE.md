# Introducing PebbleLM: a small, local-first language-model project

PebbleLM is an open-source project by Okyanus-11 exploring practical local AI, model tooling, and hands-on machine-learning experiments.

The project combines two related but distinct pieces:

- **Pebble**, the assistant experience: a CPU-oriented local chat application with memory and document retrieval.
- **The model lab:** a separate educational NumPy implementation for experimenting with corpus preparation, Transformer training, evaluation, and quantization.

## What the published model actually is

The default downloadable chat artifact, Pebble 1.0, is a Q4_K_S GGUF quantization of **Qwen2.5-1.5B-Instruct**. The original weights were developed by the Qwen team at Alibaba Cloud and distributed in GGUF format by bartowski.

PebbleLM did not train or fine-tune those published weights. The Pebble 1.0 name identifies the application-facing configuration; it does not change the model's provenance.

## Why local-first AI?

A local model can be useful for experimentation, learning, and running an assistant on hardware a person already owns. Once the model is downloaded, the local application can run without sending prompts to a hosted inference API.

PebbleLM adds a terminal chat interface, local SQLite-backed memory, and document retrieval. These are application features, not extra knowledge baked into the model weights.

## Get started

    git clone https://github.com/okyanus-11/PebbleLM.git
    cd PebbleLM
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -e ".[runtime]"
    python -m pebble download-base
    python -m pebble chat-base

On Windows, activate the virtual environment with .\.venv\Scripts\Activate.ps1.

The default GGUF is approximately 940 MB on disk. Runtime memory use is higher and depends on context length, runtime build, and hardware. PebbleLM defaults to CPU inference for its standard chat path.

## A first external evaluation

An external WeightForge ARC-Challenge run recorded **44.5% accuracy over 1,172 samples**, with the evaluation settings fingerprint 1e30d145c9f14e1c.

This is an initial result, not proof that PebbleLM outperforms the upstream Qwen model. A controlled comparison against the exact upstream checkpoint under matching settings is still pending.

## Try it and inspect the work

- [Hugging Face model](https://huggingface.co/okyanus-11/PebbleLM)
- [Project showcase](https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase)
- [PebbleLM source code](https://github.com/okyanus-11/PebbleLM)
- [Benchmark report](https://github.com/okyanus-11/PebbleLM/blob/main/BENCHMARKS.md)
- [External ARC-Challenge report](https://weightforge.ai/r/j5k-esygwxuiWzaojIoCcQ)
- [Evaluation prompts](https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval)

The static showcase is an introduction, not a hosted chat. Prompts should be run locally for private, offline use.

## What comes next

The next meaningful milestone is a controlled evaluation against the upstream Qwen2.5-1.5B-Instruct checkpoint, with matching revisions, prompts, settings, and hardware. The project will also keep improving the local application and its educational model-training pipeline.

**Maintained by Okyanus-11.**
