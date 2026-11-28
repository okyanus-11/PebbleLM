# Changelog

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
