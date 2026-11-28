# PebbleLM

A tiny, CPU-first, fully local language-model research project targeting **approximately 400 MB RAM**.

> **Status: early development.** This first milestone provides a byte tokenizer, a small decoder-only Transformer, checkpointing, and autoregressive generation. A randomly initialized model is untrained and will not produce meaningful conversation until training support is implemented.

## Goals
- Offline operation after setup; no API keys or cloud inference.
- CPU-first inference with a small default architecture.
- Transparent memory and speed benchmarks.
- Local training, checkpointing, evaluation, and quantized deployment.
- Minimal dependencies and readable implementation.

### About the 400 MB target
400 MB is a target, not a guarantee. Python, NumPy, operating system overhead, context length, and model configuration all affect resident memory. We will measure actual usage rather than claim a fixed limit.

## Quick start

Python 3.10+:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pebble info
python -m pebble init --output models/pebble-tiny.npz
python -m pebble generate --model models/pebble-tiny.npz --prompt "Hello" --max-new-tokens 30
```

Linux/macOS activation: `source .venv/bin/activate`.

**Important:** `init` creates random weights for testing the inference pipeline. It does not create a trained chatbot.

## Current components
- UTF-8 byte tokenizer (259 token IDs including special tokens).
- Small causal Transformer implemented with NumPy.
- NPZ checkpoint save/load.
- Greedy and top-k autoregressive sampling.
- CLI: `info`, `init`, and `generate`.

## Roadmap
- [x] Project foundation
- [x] Byte tokenizer and tiny Transformer
- [x] Checkpointing and generation
- [ ] Training from local text
- [ ] Resume training and validation metrics
- [ ] RAM/speed benchmarks
- [ ] Quantized inference
- [ ] Chat interface, CI, and expanded tests

## License
MIT. See [LICENSE](LICENSE).
