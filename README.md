# PebbleLM

A tiny, CPU-first, fully local language-model research project targeting **approximately 400 MB RAM**.

> **Status: early development.** PebbleLM has a statistical bigram baseline and a trainable neural bigram baseline. The decoder-only Transformer currently supports inference; full Transformer training is still under development.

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

This compact transition-count model is useful as a reference baseline, but it only considers the previous byte. The bundled smoke-test corpus is far too small to produce useful prose.

## Train and resume the neural baseline

```powershell
python -m pebble train-neural --data examples/tiny_corpus.txt --output models/pebble-neural.npz --steps 1000
python -m pebble generate --model models/pebble-neural.npz --prompt "Hello" --max-new-tokens 100
```

Continue training the same checkpoint with:

```powershell
python -m pebble train-neural --data examples/tiny_corpus.txt --output models/pebble-neural.npz --steps 500 --resume
```

The neural model learns a compact embedding and output projection with minibatch cross-entropy and Adam. Checkpoints preserve weights and Adam moments. This is still a **neural bigram**: it sees only the immediately preceding token and cannot maintain a topic or follow instructions.

## Transformer research model

```powershell
python -m pebble init --output models/pebble-transformer-untrained.npz
```

This creates random weights for testing inference. It is not a trained chatbot.

## Staged Transformer training

A first runnable training path now connects byte-window batches, Transformer hidden
states, cross-entropy, Adam, validation loss, and checkpoint resume. This milestone
updates only the vocabulary projection (`lm_head`); the attention/MLP backbone is
frozen. It is useful for exercising the complete training pipeline, but it is **not
full Transformer fine-tuning**.

Run it with:

```powershell
python -m pebble train-transformer-head --data examples/tiny_corpus.txt --output models/pebble-transformer.npz --steps 100
```

Continue the same head training with `--resume`. Use a substantially larger,
clean text corpus for meaningful experiments; the bundled corpus is only a smoke test.

## Transformer training foundations

PebbleLM now includes independently tested NumPy derivatives for:
- Stable minibatch cross-entropy.
- RMS normalization.
- Softmax.
- The tanh-approximate GELU activation used by the Transformer.

Each derivative is checked against finite-difference numerical gradients. These are training building blocks, **not yet an end-to-end Transformer trainer**.

## Current components
- UTF-8 byte tokenizer (259 token IDs including special tokens).
- Small causal Transformer implemented with NumPy for inference.
- Statistical and trainable neural bigram baselines.
- Adam optimizer and resumable neural-baseline checkpoints.
- Standalone Transformer-training gradient primitives with numerical checks.
- Local checkpoint save/load and autoregressive generation.

## Roadmap
- [x] Project foundation and byte tokenizer
- [x] NumPy Transformer inference and checkpointing
- [x] Statistical and trainable neural bigram baselines
- [x] Resume neural baseline training with optimizer state
- [x] Cross-entropy, RMSNorm, softmax, and GELU gradient primitives
- [ ] Full Transformer backpropagation and optimizer
- [ ] RAM/speed benchmarks
- [ ] Quantized Transformer inference
- [ ] Chat interface, CI, and expanded tests

## License
MIT. See [LICENSE](LICENSE).


### Transformer data pipeline

`TokenDataset` converts UTF-8 text into byte-token streams, makes a deterministic
contiguous training/validation split, and samples shifted causal windows as NumPy
batches. It is designed to feed the upcoming NumPy Transformer training loop
without loading a heavyweight ML framework.
