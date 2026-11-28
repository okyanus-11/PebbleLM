# PebbleLM 1.0.0

A CPU-first offline assistant named **Pebble**, powered by the **Pebble 1.0** local chat model, alongside a native NumPy language-model research and training stack.

> **Status: v1.0.0.** The offline assistant, local memory, document retrieval, benchmarking, and model-training tools are implemented. Pebble 1.0 is a convenient project name for the bundled model configuration; its pretrained weights are third-party assets, not weights trained from scratch by PebbleLM. See THIRD_PARTY_NOTICES.md for required model provenance and license information. The active 1.5B model uses more than 400 MB; the original 400 MB target is no longer realistic.

## Goals
- Offline operation after setup; no API keys or cloud inference.
- CPU-first inference with a small default architecture.
- Transparent memory and speed benchmarks.
- Local training, checkpointing, evaluation, and quantized deployment.
- Minimal dependencies and readable implementation.

### About the 400 MB target
The previous ~400 MB RAM goal applied to a much smaller model. The new 1.5B model is about 940 MB on disk in Q4_K_S form, and runtime RAM will be higher. The laptop has 16 GB RAM, so this is a deliberate quality-over-footprint tradeoff. Measure actual process memory on the target machine.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pebble info
```

## Get an offline chat model

The native 107k-parameter byte-level model is an educational experiment and does not produce useful conversation. For general chat, PebbleLM downloads **Pebble 1.0**, a 1.5-billion-parameter instruction model in quantized GGUF format. The Q4_K_S file is approximately 940 MB. Its weights are pretrained externally; PebbleLM does not claim to have trained them. Required upstream attribution is preserved in THIRD_PARTY_NOTICES.md.

Install the optional CPU runtime and download the model (internet is needed only for this one-time setup):

```powershell
python -m pip install -e ".[runtime]"
python -m pebble download-base
```

Then chat locally, even without an internet connection:

```powershell
python -m pebble chat-base
```

The backend explicitly disables GPU layers, memory-maps model weights, uses the ChatML format, and defaults to a 512-token context. The downloaded file is stored locally as models/pebble1.0.gguf. Model file size is not total process RAM; actual usage must be measured on the laptop. This is a compact assistant, not a frontier model, and it can make mistakes. The weights are pretrained externally and remain subject to their original license; see THIRD_PARTY_NOTICES.md.


## Pebble's private memory and knowledge

The offline chat now has a private SQLite store. Use these commands inside chat:

- /remember <fact> — save a personal memory.
- /recall <query> — search memories and indexed documents.
- /learn <file-or-folder> — index local UTF-8 text, Markdown, reStructuredText, or log files.
- /forget <memory-id> — delete one personal memory.
- /knowledge — show memory and document-index counts.

Relevant local matches are retrieved into the prompt. This is retrieval, not training. The database defaults to data/pebble-knowledge.sqlite3 and stays on your computer.

## Train your own Pebble adapter

1. Save useful conversations in chat with /save.
2. Review and curate them. Do not train on private information or material you do not have permission to use.
3. Normalize the data: python -m pebble prepare-instructions --input data/chat-history.json --output data/instructions.jsonl
4. Install optional CPU training dependencies: python -m pip install -e ".[finetune]"
5. Train a personal LoRA adapter: python -m pebble train-adapter --data data/instructions.jsonl --output models/pebble-adapter --epochs 1
6. Chat using that adapter: python -m pebble chat-adapter --adapter models/pebble-adapter

The matching 1.5B training checkpoint is downloaded and cached separately. Adapter chat uses that checkpoint in float32 on CPU, so it needs substantially more RAM than the 940 MB Pebble 1.0 GGUF chat mode and may be slow. The adapter is the part trained by this project; the base weights remain third-party weights under their own license.

## Measure the actual GGUF runtime

Run: python -m pebble benchmark-base --tokens 64

This reports generation speed and process memory where the operating system exposes it. Model file size is not the same as runtime RAM.

## Project ownership and provenance

PebbleLM's original application code, private memory system, instruction pipeline, and any LoRA adapters trained from the owner's data are maintained as Okyanus-11's project. Pebble 1.0 is the product name used by this repository for its default chat configuration, not a claim that its underlying pretrained weights were created from scratch here. The upstream model identity, license, and required notices are retained in THIRD_PARTY_NOTICES.md.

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

Use `/reset` to clear chat history, `/save [file]` to save a conversation (default `data/chat-history.json`), `/load <file>` to restore one, `/help` for commands, and `/exit` to quit. Saved conversations are local JSON files and can be reused as examples when curating future instruction-tuning data. The terminal interface is local; output quality depends entirely on the checkpoint's training.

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
