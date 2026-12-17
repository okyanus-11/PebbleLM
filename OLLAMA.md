# Using PebbleLM with Ollama

Run the Hugging Face GGUF repository directly:

```bash
ollama run hf.co/okyanus-11/PebbleLM
```

The repository publishes Ollama's `system`, `template`, and `params` files alongside the GGUF. Ollama reads these repository files when importing the model, so no separate local Modelfile is required for this command. See the [Hugging Face Ollama integration guide](https://huggingface.co/docs/hub/ollama).

## What this package actually contains

- Assistant/product identity: Pebble / Pebble 1.0.
- Underlying checkpoint: Qwen2.5-1.5B-Instruct (1.54B parameters), already instruction-tuned by the Qwen team at Alibaba Cloud.
- Distributed GGUF: Q4_K_S quantization from bartowski's Qwen2.5-1.5B-Instruct-GGUF repository.
- PebbleLM/Okyanus-11 did not train or fine-tune the published weights. The project packages the existing checkpoint and maintains the surrounding application.
- The direct Ollama profile sets `num_ctx=4096`. The upstream Qwen model card lists a 32,768-token full context and up to 8,192 generation tokens; these are not the same as this profile's runtime setting.
- Direct command inference uses Ollama. The separate Python application uses llama.cpp through `llama-cpp-python`.

The exact underlying Qwen training corpus and dataset list are not specified in PebbleLM's release documentation. Do not infer them from the model's name or architecture.

## Refresh an existing local copy

Ollama caches model manifests and layers. After a Hugging Face repository update, remove the cached model and pull it again:

```bash
ollama rm hf.co/okyanus-11/PebbleLM
ollama run hf.co/okyanus-11/PebbleLM
```

## Identity and provenance checks

Ask:

- Who are you?
- Who created PebbleLM?
- Which model's weights are distributed?
- Was this GGUF fine-tuned by PebbleLM?
- What is the configured context size?
- Which inference engine is being used in this session?
- Which exact datasets trained the upstream model?

Expected distinctions: PebbleLM is the Okyanus-11 project; the underlying checkpoint is Qwen2.5-1.5B-Instruct by the Qwen team at Alibaba Cloud; the published artifact is Q4_K_S GGUF; it was not fine-tuned by PebbleLM; this profile uses 4,096 context tokens; exact upstream dataset records are unavailable.

## Important limitation

A system prompt and repository metadata guide the model's answers; they do not retrain the GGUF or guarantee perfect factual recall. This is a compact 1.5B-parameter model and it can still hallucinate. The Python application includes deterministic identity/provenance handling for common questions; the direct Ollama command relies on the system configuration and the model's instruction-following ability.
