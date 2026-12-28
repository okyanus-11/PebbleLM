# PebbleLM 1.0 GGUF quantizations

This repository documents the additional GGUF variants published in the [Hugging Face model repository](https://huggingface.co/okyanus-11/PebbleLM/tree/main/quantizations).

| Quantization | Hub file | Relative size |
|---|---|---|
| Q3_K_M | [pebble1.0-Q3_K_M.gguf](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q3_K_M.gguf) | Smaller than Q4_K_S |
| Q4_K_S | [pebble1.0.gguf](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/pebble1.0.gguf) | Existing default |
| Q5_K_S | [pebble1.0-Q5_K_S.gguf](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q5_K_S.gguf) | Larger than Q4_K_S |
| Q5_K_M | [pebble1.0-Q5_K_M.gguf](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q5_K_M.gguf) | Larger than Q4_K_S |
| Q6_K | [pebble1.0-Q6_K.gguf](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q6_K.gguf) | Larger than Q4_K_S |
| Q8_0 | [pebble1.0-Q8_0.gguf](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q8_0.gguf) | Larger than Q4_K_S |

The five additional variants were quantized from the upstream Qwen2.5-1.5B-Instruct BF16 checkpoint. They are alternate quantizations of the same upstream weights, not five separately trained PebbleLM models. The exact SHA-256 values are published in [SHA256SUMS.txt on Hugging Face](https://huggingface.co/okyanus-11/PebbleLM/blob/main/quantizations/SHA256SUMS.txt).

For the model card, provenance, intended use, and licensing information, see [huggingface/README.md](../huggingface/README.md).
