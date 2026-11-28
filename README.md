# PebbleLM

A tiny, CPU-first, fully local language-model research project targeting **approximately 400 MB RAM**.

> **Status: experimental.** PebbleLM includes statistical and neural bigram baselines, a NumPy decoder-only Transformer, full NumPy backpropagation, resumable training, deterministic evaluation, INT8 weight-only inference, and process-level benchmarks. It is a learning/research implementation, not a competitive general-purpose assistant.

## Goals
- Offline operation after setup; no API keys or cloud inference.
- CPU-first inference with a small default architecture.
- Transparent memory and speed benchmarks.
- Local training, checkpointing, evaluation, and quantized deployment.
- Minimal dependencies and readable implementation.

### About the 400 MB target
400 MB is a target, not a guarantee. Python, NumPy, operating system overhead, context length, and model configuration all affect resident memory. Measure actual usage on the target machine.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pebble info
```

## Corpus preparation

PebbleLM accepts a UTF-8 text file or a directory. Directory loading recursively includes `.txt`, `.md`, `.rst`, `.text`, and `.log` files in deterministic order. Exact duplicates and empty documents are skipped.

```powershell
python -m pebble prepare-corpus --input data/raw --output data/combined.txt
```

Keep training and evaluation material separate. Do not evaluate on the same text used for training if you want a meaningful estimate of generalization.

## Train the full Transformer

```powershell
python -m pebble train-transformer --data data/combined.txt --output models/pebble-transformer-full.npz --steps 1000 --sequence-length 64 --batch-size 1
```

Resume from the same checkpoint with `--resume`; if you trained a non-default architecture, repeat its architecture flags when resuming. Architecture options include `--d-model`, `--n-heads`, `--n-layers`, `--d-ff`, and `--max-seq-len`; the defaults are intentionally tiny. For example, try `--d-model 128 --n-heads 4 --n-layers 4 --d-ff 512` if you have memory and patience for a larger CPU model. By default, the trainer writes a resumable checkpoint every 100 optimizer steps and prints progress every 100 steps. Change these with `--checkpoint-every` and `--log-every`; set checkpoint interval to 0 to save only at completion. If Ctrl+C interrupts training, the latest completed step and Adam state are saved so you can resume. Training updates embeddings, attention, feed-forward layers, and the vocabulary head using NumPy backpropagation and Adam. The bundled tiny corpus is only a smoke-test fixture and cannot teach useful language.

The default model is deliberately tiny (about 107k parameters). A larger clean corpus and substantial training are required before generation becomes coherent. More training cannot compensate for a poor or repetitive corpus.

## Evaluate a checkpoint

Use a separate UTF-8 evaluation file or folder. Evaluation is deterministic and counts each next-token target once. It reports cross-entropy, perplexity, and bits per token.

```powershell
python -m pebble evaluate --model models/pebble-transformer-full.npz --data data/heldout
```

Evaluation also supports quantized Transformer checkpoints:

```powershell
python -m pebble evaluate --model models/pebble-transformer-int8.npz --data data/heldout
```

Lower cross-entropy, perplexity, and bits per token are better. Compare checkpoints on the exact same held-out corpus and sequence length. These metrics measure next-byte prediction, not instruction-following or factual accuracy.

## Generate and chat

```powershell
python -m pebble generate --model models/pebble-transformer-full.npz --prompt "Hello" --max-new-tokens 100
python -m pebble chat --model models/pebble-transformer-full.npz
```

Use `/reset` to clear chat history and `/exit` to quit. The terminal interface is local; output quality depends entirely on the checkpoint's training.

## INT8 quantized inference

```powershell
python -m pebble quantize --model models/pebble-transformer-full.npz --output models/pebble-transformer-int8.npz
python -m pebble generate --model models/pebble-transformer-int8.npz --prompt "Hello" --max-new-tokens 100
```

Weights use symmetric per-output-channel INT8 quantization with float32 activations. The runtime currently dequantizes matrices for NumPy matmul. This reduces persistent weight storage but does not promise a matching reduction in total process RSS or faster inference. Quantized checkpoints are inference-only; retain the float32 checkpoint for training.

## Benchmark

```powershell
python -m pebble benchmark --model models/pebble-transformer-full.npz --prompt "Hello" --tokens 64
```

The benchmark reports generation speed and process memory, including Python and NumPy overhead. Autoregressive generation reuses per-layer key/value caches so each new token does not recompute the entire prefix. RSS and Windows private bytes are different measurements.

## Baselines

- `train`: smoothed statistical byte bigram.
- `train-neural`: trainable neural next-byte bigram.
- `train-transformer-head`: staged experiment that trains only the vocabulary head.
- `train-transformer`: full decoder training.

The bigram models only condition on one previous byte and are not chat models.

## Architecture

- 259-token UTF-8 byte vocabulary (256 byte values plus BOS, EOS, PAD).
- Small decoder-only Transformer implemented in NumPy.
- RMSNorm, causal multi-head self-attention, GELU feed-forward blocks.
- Manual reverse-mode differentiation, Adam, global gradient clipping, and resumable optimizer state.
- Deterministic corpus loading, train/validation windows, and held-out evaluation.
- Incremental per-layer key/value caching for autoregressive generation, with context-window rollover.\n- UTF-8-constrained autoregressive sampling with top-k, top-p, and repetition penalty.
- Symmetric per-output-channel INT8 weight-only checkpoint conversion.

## Honest limitations

PebbleLM is an educational, tiny language-model laboratory. It is **not yet a useful general-purpose conversational LLM**. Its byte-level tokenizer makes sequences long, its architecture is very small, and the quality of its output depends on training data and compute. The ~400 MB figure is a target, not a measured guarantee. INT8 currently compresses stored weights but dequantizes them for computation.

## Development

```powershell
python -m pytest
```

## License

MIT. See [LICENSE](LICENSE).
