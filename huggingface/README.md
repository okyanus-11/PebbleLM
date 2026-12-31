---
license: apache-2.0
pipeline_tag: text-generation
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
  - gguf
  - qwen2
  - quantized
  - cpu
  - offline
  - chatml
  - llama-cpp
  - conversational
  - local-llm
  - small-language-model
---

<div align="center">

# 🪨 PebbleLM

### Pebble 1.0 · A compact, CPU-friendly local chat model package

<p>
  <a href="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fokyanus-11%2FPebbleLM&query=downloads&label=Hugging%20Face%20downloads&color=yellow&style=for-the-badge"><img src="https://img.shields.io/badge/Hugging%20Face-4%2C140%2B%20downloads-yellow?style=for-the-badge" alt="4,140+ downloads"></a>
  <a href="https://github.com/okyanus-11/PebbleLM"><img src="https://img.shields.io/badge/Project-GitHub-242938?style=for-the-badge&logo=github" alt="GitHub repository"></a>
  <a href="https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase"><img src="https://img.shields.io/badge/Explore-Quantizations-8B9CF6?style=for-the-badge" alt="Quantization showcase"></a>
</p>

**Local-first · Six GGUF variants · Offline inference after download**

</div>

> **Thanks for 4,140+ downloads!** PebbleLM is maintained by **[Okyanus-11](https://github.com/okyanus-11)**. This repository distributes a convenient local model package and quantization options.

<details>
<summary><strong>Important model provenance note</strong></summary>

Pebble 1.0 is a renamed copy of a third-party quantized checkpoint. It is **not a model trained from scratch by PebbleLM**, and it is **not a fine-tune created by this project**. The underlying weights remain Qwen2.5-1.5B-Instruct.

</details>

[**Get the source code**](https://github.com/okyanus-11/PebbleLM) · [**Project showcase**](https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase) · [**Evaluation prompts**](https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval)

---

## Model provenance

| Field | Details |
|---|---|
| Application-facing name | Pebble 1.0 |
| Upstream model | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| GGUF distribution | [bartowski/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF) |
| Upstream GGUF filename | Qwen2.5-1.5B-Instruct-Q4_K_S.gguf |
| File in this repository | pebble1.0.gguf |
| Quantization | Q4_K_S |
| Approximate file size | 940 MB |
| Runtime | llama.cpp via llama-cpp-python |
| Inference target | CPU (GPU layers disabled by PebbleLM's default runtime) |
| Upstream license | Apache-2.0 |

The file was renamed for the PebbleLM application. Renaming does not change the upstream model's authorship, provenance, or license. Alibaba Cloud / the Qwen team created the underlying Qwen model; Okyanus-11 created and maintains the PebbleLM application and its project-specific code.

## Available GGUF quantizations

The model repository provides six interchangeable GGUF files for the same Qwen2.5-1.5B-Instruct weights. Each file is also mirrored in GitHub LFS.

| Quantization | Hugging Face file | GitHub LFS mirror | Relative size |
|---|---|---|---|
| Q3_K_M | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q3_K_M.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q3_K_M.gguf) | Smaller than Q4_K_S |
| Q4_K_S | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/pebble1.0.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/pebble1.0.gguf) | Existing default |
| Q5_K_S | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q5_K_S.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q5_K_S.gguf) | Larger than Q4_K_S |
| Q5_K_M | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q5_K_M.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q5_K_M.gguf) | Larger than Q4_K_S |
| Q6_K | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q6_K.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q6_K.gguf) | Larger than Q4_K_S |
| Q8_0 | [GGUF](https://huggingface.co/okyanus-11/PebbleLM/resolve/main/quantizations/pebble1.0-Q8_0.gguf) | [GGUF](https://github.com/okyanus-11/PebbleLM/blob/main/quantizations/pebble1.0-Q8_0.gguf) | Larger than Q4_K_S |

The five additional variants were quantized from the upstream Qwen2.5-1.5B-Instruct BF16 checkpoint. They are storage/precision alternatives of the same upstream weights, not separately trained or fine-tuned PebbleLM models. SHA-256 checksums for all six files are published in [quantizations/SHA256SUMS.txt](https://huggingface.co/okyanus-11/PebbleLM/blob/main/quantizations/SHA256SUMS.txt).

## Pebble identity and Ollama

The GGUF files contain the underlying Qwen2.5-1.5B-Instruct weights. They do **not** contain a PebbleLM fine-tune or a learned Pebble identity. When Pebble answers as Pebble, that identity is supplied by a runtime system prompt. All three Pebble Ollama profile files (`system`, `template`, and `params`) are retained under `ollama-config/` rather than the repository root. Root-level auxiliary files become extra layers in Hugging Face's generated Ollama manifest and can trigger the known `no Location header` downloader failure in affected Ollama releases. A bare `hf.co` import uses the GGUF's embedded chat template and Ollama defaults. To get Pebble's identity and parameters reliably, use the local profile helper. The Apache license text is kept under `licenses/`.

### Direct Hugging Face import

Ollama supports direct GGUF imports from Hugging Face using a quantization tag:

```bash
ollama run hf.co/okyanus-11/PebbleLM:Q3_K_M
ollama run hf.co/okyanus-11/PebbleLM:Q4_K_S
ollama run hf.co/okyanus-11/PebbleLM:Q5_K_S
ollama run hf.co/okyanus-11/PebbleLM:Q5_K_M
ollama run hf.co/okyanus-11/PebbleLM:Q6_K
ollama run hf.co/okyanus-11/PebbleLM:Q8_0
```

### If Ollama reports `http: no Location header in response`

This exact error is being tracked in the Ollama project as [issue #20912](https://github.com/ollama/ollama/issues/20912). The proposed [PR #20939](https://github.com/ollama/ollama/pull/20939) explains that Ollama's download path can incorrectly expect a redirect `Location` header when a registry serves a blob directly with HTTP 200. As of December 28, 2026, that pull request is still open. This is an Ollama-side download issue, not evidence that the Pebble GGUF failed its checksum.

For a local import that avoids the remote Ollama pull path, clone the [PebbleLM source repository](https://github.com/okyanus-11/PebbleLM), install the Hub client, and run the helper with the desired quantization:

```bash
python -m pip install -U huggingface_hub
python scripts/create_ollama_profile.py Q3_K_M
ollama run pebble-q3
```

The helper supports all six published variants. It downloads the selected file, checks its SHA-256 against the release manifest, and creates a local Ollama profile with Pebble's runtime system prompt. Change the argument to `Q4_K_S`, `Q5_K_S`, `Q5_K_M`, `Q6_K`, or `Q8_0` for the other variants.

#### Manual local GGUF import

If the direct Hugging Face pull still fails, use a GGUF file that is already downloaded locally. Create an Ollama Modelfile that points directly to it:

```bash
cat > Modelfile <<'EOF'
FROM /absolute/path/to/model.gguf
EOF

ollama create my-local-model -f Modelfile
ollama run my-local-model
```

Replace the example path with the actual GGUF path and choose a local model name. This bypasses Ollama's remote Hugging Face download/redirect path; it does not repair the remote downloader itself. Keep the original GGUF file in place while using the local Ollama model.



## Project showcase

The [PebbleLM Quantization Library](https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase) is a free static catalog and download selector for all six published GGUF variants: Q3_K_M, Q4_K_S, Q5_K_S, Q5_K_M, Q6_K, and Q8_0. It links directly to the files in this model repository. **It does not run inference in the browser or host a chat service.** Download a GGUF and run it locally using the PebbleLM application.

## Evaluation

An external WeightForge ARC-Challenge evaluation completed on December 21, 2026.

| Benchmark | Accuracy | Samples | Settings fingerprint |
|---|---:|---:|---|
| ARC-Challenge | **44.5%** | 1,172 | 1e30d145c9f14e1c |

- **Evaluation platform:** WeightForge
- **Hardware:** NVIDIA RTX PRO 4000 Blackwell
- **Reasoning control:** None
- **Full report:** [View the WeightForge evaluation](https://weightforge.ai/r/j5k-esygwxuiWzaojIoCcQ)
- **Detailed results and comparison plan:** [BENCHMARKS.md](https://github.com/okyanus-11/PebbleLM/blob/main/BENCHMARKS.md)

This is an initial external result, not a comparison against the upstream Qwen2.5-1.5B-Instruct model. A controlled base-model comparison is pending. The result should not be interpreted as evidence that PebbleLM outperforms its upstream model.

A small [evaluation prompt dataset](https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval) is also provided for smoke testing. It is not a standardized benchmark and must not be conflated with ARC-Challenge.

## Intended use

- Local, interactive text generation and assistant-style conversations.
- CPU-based experimentation on consumer computers.
- Use through the PebbleLM terminal chat, which adds its own system prompt and local SQLite-based memory/document retrieval.

## Limitations

- This is a compact 1.5B-parameter instruction model, not a frontier model. It can produce incorrect, incomplete, or outdated information.
- Quantization reduces model-file size but can affect output quality compared with higher-precision weights.
- CPU inference speed varies substantially by processor and runtime build.
- The model's context capacity and generation behavior are constrained by the selected runtime settings.
- PebbleLM's local memory and document retrieval are application features; they are not additional training performed on these weights.
- Do not rely on model output as the sole basis for medical, legal, financial, or other high-impact decisions.

## License and attribution

The model weights in this repository are distributed under the upstream **Apache License 2.0**. The complete upstream license text is provided at [licenses/LICENSE-Apache-2.0.txt](https://huggingface.co/okyanus-11/PebbleLM/blob/main/licenses/LICENSE-Apache-2.0.txt). The original PebbleLM application code has a separate MIT license, provided as LICENSE-PebbleLM.

- Upstream model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Upstream GGUF repository: https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF
- Full project and application source: https://github.com/okyanus-11/PebbleLM
- Additional notices: THIRD_PARTY_NOTICES.md

PebbleLM and Pebble 1.0 are project/application names used by Okyanus-11. They do not imply ownership of or authorship over the underlying Qwen weights.
