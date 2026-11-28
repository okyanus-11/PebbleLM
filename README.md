# PebbleLM

A tiny, CPU-first, fully local language-model research project targeting **approximately 400 MB RAM**.

> **Status: early development.** PebbleLM now has a statistical bigram baseline and a trainable neural bigram baseline. The decoder-only Transformer is implemented for inference experiments, but Transformer gradient training is not implemented yet.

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

## Train the statistical baseline

```powershell
python -m pebble train --data examples/tiny_corpus.txt --output models/pebble-bigram.npz
```

This compact transition-count model is useful as a reference baseline, but it only considers the previous byte. The bundled 232-byte smoke-test corpus is far too small to produce useful prose.

## Train the neural baseline

```powershell
python -m pebble train-neural --data examples/tiny_corpus.txt --output models/pebble-neural.npz --steps 1000
python -m pebble generate --model models/pebble-neural.npz --prompt "Hello" --max-new-tokens 100
```

This model learns a 32-dimensional embedding and output projection with minibatch cross-entropy and Adam. It reports training and held-out validation loss and saves a reloadable checkpoint. It is still a **neural bigram**: it sees only the immediately preceding token, so it cannot maintain a topic or follow instructions. The tiny bundled corpus is only for pipeline tests; use a larger, clean UTF-8 corpus for meaningful experiments.

## Transformer research model

```powershell
python -m pebble init --output models/pebble-transformer-untrained.npz
```

This creates random weights for testing the inference pipeline. It does not create a trained chatbot.

## Current components
- UTF-8 byte tokenizer (259 token IDs including special tokens).
- Small causal Transformer implemented with NumPy.
- Statistical bigram baseline and trainable neural bigram baseline.
- Adam optimizer and train/validation cross-entropy for the neural baseline.
- Local checkpoint save/load and autoregressive generation.
- CLI: `info`, `init`, `train`, `train-neural`, and `generate`.

## Roadmap
- [x] Project foundation
- [x] Byte tokenizer and tiny Transformer
- [x] Transformer checkpointing and generation
- [x] Statistical baseline and checkpointing
- [x] Trainable neural baseline with Adam and validation loss
- [ ] Backpropagation and optimizer for the Transformer
- [ ] Resume training
- [ ] RAM/speed benchmarks
- [ ] Quantized Transformer inference
- [ ] Chat interface, CI, and expanded tests

## License
MIT. See [LICENSE](LICENSE).
