# Changelog

## 0.5.0

- Added persistent private SQLite memory and local document retrieval to offline chat.
- Added instruction-data normalization and deduplication for locally saved conversations.
- Added CPU LoRA adapter training and a local adapter chat mode.
- Added direct benchmark reporting for the quantized GGUF model.
- Set project code copyright to Okyanus while preserving third-party model provenance and license obligations.


## 0.4.0

- Replaced the default 360M SmolLM2 bootstrap with Qwen2.5-1.5B-Instruct Q4_K_S (about 940 MB on disk).
- Kept CPU-only mmap inference and explicit ChatML formatting.
- Updated download validation and CLI defaults for the larger quantized model.
- Documented the tradeoff: stronger 1.5B model, but the old ~400 MB memory target no longer applies.


## 0.3.1

- Added local conversation save/load with JSON validation and atomic saves.
- Added an in-chat help command and clearer chat controls.


## 0.3.0

- Added an offline chat bootstrap using pretrained SmolLM2-360M-Instruct GGUF weights through an optional CPU-only llama.cpp runtime.
- Added atomic one-time model download, multi-turn chat, and memory-conscious context defaults.
- Documented external weight provenance and retained the native NumPy architecture/training stack separately.

## 0.2.0

- Added full NumPy decoder-only Transformer training with Adam and resumable optimizer state.
- Added periodic, atomic checkpoints and graceful Ctrl+C recovery.
- Added configurable Transformer width, depth, feed-forward size, and context length.
- Added deterministic held-out evaluation with cross-entropy, perplexity, and bits-per-token metrics.
- Added symmetric per-output-channel INT8 checkpoint conversion and quantized inference.
- Added incremental key/value caching for autoregressive generation.
- Reduced token-dataset storage overhead with direct UTF-8 byte-array conversion.
- Added recursive local corpus preparation, process-level benchmarks, and multi-turn terminal chat.
- Added CI across supported Python versions, including Python 3.14, plus source/wheel build verification.

### Limitations

PebbleLM remains an experimental, very small byte-level language model. Coherent output requires a much larger, high-quality training corpus and substantial training. The 400 MB RAM figure is a target, not a measured guarantee. INT8 reduces stored weight size; current inference dequantizes weights for NumPy matrix multiplication.
