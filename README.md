# PebbleLM

A tiny, CPU-first, fully local language-model research project targeting **approximately 400 MB RAM**.

> **Status: early development.** PebbleLM has statistical and neural bigram baselines, NumPy Transformer inference, and an experimental full-Transformer training path. The trainer is newly implemented and still needs local validation and memory/performance benchmarking.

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

## Build a corpus from a folder

Training commands accept either one UTF-8 text file or a directory. Directory
loading recursively includes `.txt`, `.md`, `.rst`, `.text`, and `.log`
files in deterministic order. Empty and exact duplicate documents are skipped;
invalid UTF-8 is reported rather than silently corrupted.

Prepare and inspect a combined corpus:

```powershell
python -m pebble prepare-corpus --input data/raw --output data/combined.txt
```

Or pass the folder directly to a training command:

```powershell
python -m pebble train-transformer --data data/raw --output models/pebble-transformer-full.npz --steps 1000 --sequence-length 64 --batch-size 1
```

The loader is fully local and does not download or upload source material.

## Full Transformer training (experimental)

The new `train-transformer` command performs reverse-mode differentiation through
the complete decoder: RMS normalization, causal multi-head attention, residual
connections, GELU, feed-forward layers, embeddings, and the vocabulary head.
Adam updates every parameter group, applies global gradient clipping, and saves
optimizer moments so training can resume.

```powershell
python -m pebble train-transformer --data examples/tiny_corpus.txt --output models/pebble-transformer-full.npz --steps 100 --sequence-length 32 --batch-size 1
```

Resume the same checkpoint by adding `--resume`. Use a larger, clean corpus for
real experiments; the bundled corpus is only a smoke test. This implementation
is CPU-first and NumPy-only, but its actual RAM use and training speed must be
measured on the target machine. The earlier `train-transformer-head` command
remains available for head-only experiments.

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
- Full NumPy Transformer backpropagation, Adam, global gradient clipping, and resumable optimizer checkpoints.
- Finite-difference test for an attention projection gradient.
- Local checkpoint save/load, UTF-8-constrained autoregressive generation, autoregressive sampling controls, and a process-level inference benchmark.

## INT8 quantized inference

Convert a trained float32 Transformer checkpoint to an inference-only INT8 checkpoint:

```powershell
python -m pebble quantize --model models/pebble-transformer-full.npz --output models/pebble-transformer-int8.npz
python -m pebble generate --model models/pebble-transformer-int8.npz --prompt "Hello" --max-new-tokens 100
```

Weights use symmetric per-output-channel INT8 quantization with float32 activations.
The runtime dequantizes matrices for NumPy matmul. This reduces persistent weight
storage, but does not promise a 4x reduction in total process RSS or faster inference.
Quantized checkpoints are inference-only; keep the float32 checkpoint for training.

## Inference benchmark

Measure autoregressive CPU speed and process memory for a Transformer checkpoint:

```powershell
python -m pebble benchmark --model models/pebble-transformer-full.npz --prompt "Hello" --tokens 64
```

The command performs a short greedy warm-up, times generation, and reports
current/peak process resident memory (plus private bytes on Windows). These
measurements include Python and NumPy overhead, not just model weights. Results
vary with context length, machine load, and operating system.

## Interactive local chat

Start a multi-turn terminal conversation with a trained Transformer checkpoint:

\`\`\`powershell
python -m pebble chat --model models/pebble-transformer-full.npz
\`\`\`

Use `/reset` to clear the conversation context and `/exit` to quit. PebbleLM
keeps recent complete turns within the model context window. This is a basic
terminal interface, not a claim that a tiny model trained on the bundled smoke-test
corpus will behave like a capable assistant.

## Roadmap
- [x] Project foundation and byte tokenizer
- [x] NumPy Transformer inference and checkpointing
- [x] Statistical and trainable neural bigram baselines
- [x] Resume neural baseline training with optimizer state
- [x] Cross-entropy, RMSNorm, softmax, and GELU gradient primitives
- [x] Full Transformer backpropagation and optimizer (experimental; local validation pending)
- [x] Initial RAM/speed benchmark command (process RSS and tokens/second)
- [x] Recursive local text-corpus ingestion and duplicate filtering
- [x] INT8 weight-only Transformer conversion and inference
- [x] Basic multi-turn terminal chat interface\n- [ ] CI and expanded tests

## License
MIT. See [LICENSE](LICENSE).


### Transformer data pipeline

`TokenDataset` converts UTF-8 text into byte-token streams, makes a deterministic
contiguous training/validation split, and samples shifted causal windows as NumPy
batches. It is designed to feed the upcoming NumPy Transformer training loop
without loading a heavyweight ML framework.
