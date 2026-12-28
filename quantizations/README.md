# PebbleLM 1.0 GGUF quantizations

PebbleLM publishes six interchangeable GGUF files for the same upstream Qwen2.5-1.5B-Instruct weights. The five additional variants live in this directory; the original Q4_K_S file remains at the repository root.

All six files are hosted in the public [Hugging Face model repository](https://huggingface.co/okyanus-11/PebbleLM) and mirrored in [GitHub LFS](https://github.com/okyanus-11/PebbleLM).

| Variant | Hugging Face file | GitHub LFS mirror | Relative size |
|---|---|---|---|
| Q3_K_M | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q3_K_M.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q3_K_M.gguf) | Smallest |
| Q4_K_S | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/pebble1.0.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/pebble1.0.gguf) | Original default |
| Q5_K_S | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q5_K_S.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q5_K_S.gguf) | Larger than Q4_K_S |
| Q5_K_M | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q5_K_M.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q5_K_M.gguf) | Larger than Q4_K_S |
| Q6_K | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q6_K.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q6_K.gguf) | Higher precision |
| Q8_0 | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q8_0.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q8_0.gguf) | Largest |

The five additional variants were quantized from the upstream Qwen2.5-1.5B-Instruct BF16 checkpoint. They are alternate quantizations of the same upstream weights, not separately trained or fine-tuned PebbleLM models. The Q4_K_S file is a renamed upstream bartowski quantization. The six-entry [SHA-256 manifest](SHA256SUMS.txt) records the exact bytes published in this release.

## Run a variant directly with Ollama

Hugging Face supports direct Ollama imports using a quantization tag:

```bash
ollama run hf.co/okyanus-11/PebbleLM:Q3_K_M
ollama run hf.co/okyanus-11/PebbleLM:Q4_K_S
ollama run hf.co/okyanus-11/PebbleLM:Q5_K_S
ollama run hf.co/okyanus-11/PebbleLM:Q5_K_M
ollama run hf.co/okyanus-11/PebbleLM:Q6_K
ollama run hf.co/okyanus-11/PebbleLM:Q8_0
```

The Hub repository also publishes `system`, `template`, and `params` files for the Pebble runtime identity and sampling configuration. These are runtime settings; they do not fine-tune or alter the GGUF weights.

## Ollama download error workaround

Some Ollama builds can fail with `http: no Location header in response` after the main GGUF download completes. This matches an upstream Ollama registry-download bug tracked in [ollama/ollama#20912](https://github.com/ollama/ollama/issues/20912), with a proposed fix in [ollama/ollama#20939](https://github.com/ollama/ollama/pull/20939). The failure is in Ollama's handling of a direct HTTP 200 blob response; it is not evidence that a Pebble GGUF is corrupt.

For a local import that avoids the remote Ollama pull path, clone this repository, install the Hub client, then create the profile for the desired variant:

```bash
python -m pip install -U huggingface_hub
python scripts/create_ollama_profile.py Q3_K_M
ollama run pebble-q3
```

The helper supports all six variants. Change the argument and resulting model name for another quantization; it downloads the selected file, checks its SHA-256 against the published manifest, and creates a local Ollama model with Pebble's runtime system prompt.

For model provenance, intended use, and licensing, see the [Hugging Face model card](../huggingface/README.md).
