# Changelog

## 1.0.0

- Published and checksum-verified all six GGUF quantizations on Hugging Face and GitHub LFS, including the Q4_K_S default mirror.
- Added a six-file SHA-256 manifest and automated checks for the Hub assets and Ollama runtime configuration.
- Added a local Ollama profile helper for all six quantizations to work around the upstream `http: no Location header in response` pull issue.

- Established Pebble 1.0 as the default local chat model name and models/pebble1.0.gguf as its default local filename.
- Added automatic migration of the previously downloaded default model file to the new Pebble 1.0 filename.
- Updated README and CLI wording for the v1.0.0 release while preserving required third-party model provenance in THIRD_PARTY_NOTICES.md.
- Added a local identity-check command for verifying Pebble's response to a model-identity prompt.


## 0.5.0

- Added persistent private SQLite memory and local document retrieval to offline chat.
- Added instruction-data normalization and deduplication for locally saved conversations.
- Added CPU LoRA adapter training and a local adapter chat mode.
- Added direct benchmark reporting for the quantized GGUF model.
- Set project code copyright to Okyanus while preserving third-party model provenance and license obligations.


## 0.4.0

- Replaced the default 360M chat bootstrap with a quantized 1.5B instruction model (about 940 MB on disk), now branded Pebble 1.0 in the application.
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
