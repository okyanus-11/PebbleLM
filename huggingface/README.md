---
license: apache-2.0
license_link: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/LICENSE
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

# PebbleLM — Pebble 1.0

**A CPU-friendly, local chat configuration distributed by Okyanus-11.**

Pebble 1.0 is the model package used by the PebbleLM application. It is a renamed copy of a third-party quantized checkpoint; it is **not a model trained from scratch by PebbleLM** and it is **not a fine-tune created by this project**.

[**Project showcase**](https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase) · [**Source code**](https://github.com/okyanus-11/PebbleLM) · [**Evaluation prompts**](https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval)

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

The GGUF files contain the underlying Qwen2.5-1.5B-Instruct weights. They do **not** contain a PebbleLM fine-tune or a learned Pebble identity. When Pebble answers as Pebble, that identity is supplied by a runtime `SYSTEM` prompt. The Hub's Ollama configuration files (`system`, `template`, and `params`) provide that runtime configuration for compatible direct Ollama imports. This changes the assistant's configured behavior; it does not modify or retrain the GGUF weights.

For a manual local Q3_K_M import, download the Q3 file and use the repository's [Modelfile.q3](https://github.com/okyanus-11/PebbleLM/blob/main/Modelfile.q3):

```bash
hf download okyanus-11/PebbleLM quantizations/pebble1.0-Q3_K_M.gguf --local-dir .
ollama create pebble-q3 -f Modelfile.q3
ollama run pebble-q3
```

For Q4_K_S, see the root [Modelfile](https://github.com/okyanus-11/PebbleLM/blob/main/Modelfile). If a direct `hf.co` import fails in a particular Ollama version, the local Modelfile route avoids relying on that remote import path.

Download a variant using Python, without the Hugging Face CLI:

```python
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="okyanus-11/PebbleLM",
    filename="quantizations/pebble1.0-Q6_K.gguf",
    local_dir="models",
)
print(path)
```

## Download and run

The simplest supported path is to use the PebbleLM application repository and download this exact file from the Hub.

### 1. Get the application

    git clone https://github.com/okyanus-11/PebbleLM.git
    cd PebbleLM
    python -m venv .venv

Activate the environment:

**Windows PowerShell**

    .\.venv\Scripts\Activate.ps1

**Linux / macOS**

    source .venv/bin/activate

Install the application and its optional CPU inference runtime:

    python -m pip install -e ".[runtime]"

### 2. Download Pebble 1.0 from this repository

Install the Hugging Face CLI if it is not already available:

    python -m pip install -U huggingface_hub

Download the model file into the application's models directory:

    hf download okyanus-11/PebbleLM pebble1.0.gguf --local-dir models

### 3. Start chatting

    python -m pebble chat-base --model models/pebble1.0.gguf

The default PebbleLM runtime uses a 4,096-token context window, CPU inference, and memory-mapped model loading. You can change the context and response length:

    python -m pebble chat-base --model models/pebble1.0.gguf --context 2048 --max-new-tokens 128

A larger context generally requires more memory. Actual RAM use depends on the operating system, runtime build, context size, and conversation.

> **Important:** The application's python -m pebble download-base command downloads the upstream GGUF from the bartowski repository. Use the hf download command above if you specifically want the copy hosted in this PebbleLM model repository.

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

The model weights in this repository are distributed under the upstream **Apache License 2.0**. The Apache-2.0 license text is provided as LICENSE; the original PebbleLM application code has a separate MIT license, provided as LICENSE-PebbleLM.

- Upstream model card: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- Upstream GGUF repository: https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF
- Full project and application source: https://github.com/okyanus-11/PebbleLM
- Additional notices: THIRD_PARTY_NOTICES.md

PebbleLM and Pebble 1.0 are project/application names used by Okyanus-11. They do not imply ownership of or authorship over the underlying Qwen weights.
