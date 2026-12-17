# Using PebbleLM with Ollama

Run the Hugging Face GGUF repository directly:

```bash
ollama run hf.co/okyanus-11/PebbleLM
```

The repository publishes Ollama's `system`, `template`, and `params` files alongside the GGUF. These files provide Pebble's identity instructions, the Qwen2.5 ChatML conversation template, and generation settings. No separate local Modelfile is required.

## Refresh an existing local copy

Ollama caches the model manifest and layers. After the Hugging Face repository is updated, remove the cached model and pull it again to ensure the latest repository configuration is used:

```bash
ollama rm hf.co/okyanus-11/PebbleLM
ollama run hf.co/okyanus-11/PebbleLM
```

## Identity smoke test

Ask:

- Who are you?
- Who created PebbleLM?
- Who developed the underlying pretrained model?
- Are you made by Anthropic?

Expected attribution:

- Assistant identity: Pebble, the assistant distributed by PebbleLM.
- Project creator and maintainer: Okyanus-11.
- Underlying pretrained model: Qwen2.5-1.5B-Instruct, developed by the Qwen team at Alibaba Cloud.
- Anthropic did not create PebbleLM.

## Important limitation

A system prompt and repository metadata guide the model's answers; they do not retrain the GGUF or guarantee that a small language model will never hallucinate. PebbleLM's Python runtime includes deterministic identity handling for identity and provenance questions:

```bash
python -m pebble chat-base
```
