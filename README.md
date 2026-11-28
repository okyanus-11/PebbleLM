# PebbleLM

A tiny, CPU-first, fully local language-model research project targeting **approximately 400 MB RAM**.

> **Status: early development.** PebbleLM now includes a trainable byte-level bigram baseline for learning from local text. The small decoder-only Transformer is implemented for research, but its weights are still randomly initialized: Transformer gradient training is not implemented yet.

## Goals
- Offline operation after setup; no API keys or cloud inference.
- CPU-first inference with a small default architecture.
- Transparent memory and speed benchmarks.
- Local training, checkpointing, evaluation, and quantized deployment.
- Minimal dependencies and readable implementation.

### About the 400 MB target
400 MB is a target, not a guarantee. Python, NumPy, operating system overhead, context length, and model configuration all affect resident memory. We will measure actual usage rather than claim a fixed limit.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pebble info
```

## Train on your own text

Put UTF-8 text in a local file, then run:

```powershell
python -m pebble train --data examples/tiny_corpus.txt --output models/pebble-bigram.npz
python -m pebble generate --model models/pebble-bigram.npz --prompt "Hello" --max-new-tokens 100
```

The trainer builds a compact 259 × 259 byte-transition table. It is extremely small and learns local next-byte patterns, but it is a **bigram statistical baseline**, not a conversational Transformer. It will imitate patterns in its corpus rather than understand instructions. More varied, clean training text generally gives it more useful patterns.

## Transformer research model

```powershell
python -m pebble init --output models/pebble-transformer-untrained.npz
```

This creates random weights for testing the inference pipeline. It does not create a trained chatbot.

## Current components
- UTF-8 byte tokenizer (259 token IDs including special tokens).
- Small causal Transformer implemented with NumPy.
- Compact trainable bigram language-model baseline.
- Local text-corpus training and checkpoint save/load for the baseline.
- Corpus perplexity measurement.
- Autoregressive generation.
- CLI: `info`, `init`, `train`, and `generate`.

## Roadmap
- [x] Project foundation
- [x] Byte tokenizer and tiny Transformer
- [x] Transformer checkpointing and generation
- [x] Local-corpus training baseline
- [x] Baseline checkpointing and perplexity
- [ ] Backpropagation and optimizer for the Transformer
- [ ] Resume training and validation metrics
- [ ] RAM/speed benchmarks
- [ ] Quantized Transformer inference
- [ ] Chat interface, CI, and expanded tests

## License
MIT. See [LICENSE](LICENSE).
