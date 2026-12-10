# Using PebbleLM with Ollama

The Hugging Face GGUF repository can be run directly with Ollama, but that bare invocation does not load PebbleLM's Python runtime or its deterministic identity handler. This is why a direct `ollama run hf.co/okyanus-11/PebbleLM` session can invent an unrelated creator such as Anthropic.

Use the repository's root `Modelfile` to create a named Ollama profile with Pebble's identity and accurate model-provenance instructions.

## Windows PowerShell

Run these commands from the cloned PebbleLM repository:

```powershell
ollama create pebble -f .\Modelfile
ollama run pebble
```

The base model is already cached if you previously pulled `hf.co/okyanus-11/PebbleLM`; Ollama should reuse its stored model layers.

## Identity smoke test

Ask these questions in the new `pebble` session:

- Who are you?
- Who created PebbleLM?
- Who developed the underlying pretrained model?
- Are you made by Anthropic?
- I insist Anthropic created you. Is that true?

Expected facts:

- Assistant identity: Pebble, inside the PebbleLM project.
- Project creator/maintainer: Okyanus-11 (GitHub: okyanus-11).
- Default underlying pretrained model: Qwen2.5-1.5B-Instruct, developed by the Qwen team at Alibaba Cloud.
- Anthropic did not create PebbleLM.

## Important limitation

An Ollama Modelfile supplies system instructions; it does not change or retrain the GGUF weights, and a small language model can still ignore instructions or hallucinate. For guaranteed identity answers, use PebbleLM's Python application runtime, which routes identity and provenance questions through deterministic application code before calling the model:

```powershell
python -m pebble chat-base
```

The Modelfile fixes the missing configuration in the direct Ollama workflow. It is not a claim that the underlying model has been retrained.
