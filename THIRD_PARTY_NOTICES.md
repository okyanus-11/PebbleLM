# Third-party model notices

## Pebble 1.0 default chat weights

Pebble 1.0 is the name used by PebbleLM for its default local chat configuration and local model file (models/pebble1.0.gguf). The underlying pretrained weights are not original PebbleLM weights and were not trained by Okyanus-11.

- Upstream model: Qwen2.5-1.5B-Instruct, GGUF quantization.
- Quantized distribution: bartowski/Qwen2.5-1.5B-Instruct-GGUF.
- Upstream file: Qwen2.5-1.5B-Instruct-Q4_K_S.gguf.
- Upstream model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Quantized file source: https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF
- License: Apache-2.0 for the upstream model; consult the upstream model card and repository for the complete license and notice terms.

The Pebble 1.0 name is an application-facing product label. It does not change the identity, authorship, or license of the underlying pretrained weights. Required upstream notices must accompany redistribution of those weights.

## Additional GGUF quantizations

The additional files under `quantizations/` are Q3_K_M, Q5_K_S, Q5_K_M, Q6_K, and Q8_0 quantizations of the upstream Qwen2.5-1.5B-Instruct BF16 checkpoint. They were produced with the CPU quantization tools from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), not by training or fine-tuning model weights.

The underlying model remains Qwen2.5-1.5B-Instruct. The additional GGUF files are distributed under the upstream Apache-2.0 license. Preserve the upstream model card, LICENSE, and required notices when redistributing these files. The existing Q4_K_S file remains the separately sourced quantized distribution identified above.

## Project ownership

PebbleLM's original application code and project-specific additions are maintained by Okyanus-11 (okyanus-11). This ownership statement does not claim authorship of third-party pretrained weights.
