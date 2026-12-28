# Using PebbleLM with Ollama

Run the Hugging Face GGUF repository directly:

```bash
ollama run hf.co/okyanus-11/PebbleLM
```

All custom Ollama files (`system`, `template`, and `params`) remain under `ollama-config/`; the root-level copies are removed because they become extra download layers that trigger the known `no Location header` bug in affected Ollama releases. The Apache-2.0 license remains available at [licenses/LICENSE-Apache-2.0.txt](https://huggingface.co/okyanus-11/PebbleLM/blob/main/licenses/LICENSE-Apache-2.0.txt), while the model card declares `apache-2.0`. A bare `hf.co` import uses the GGUF-embedded chat template and Ollama defaults, without the Pebble system prompt. To run Pebble with the correct identity and sampling settings, create local profiles as shown below. See the [Hugging Face Ollama integration guide](https://huggingface.co/docs/hub/ollama).

## What this package actually contains

- Assistant/product identity: Pebble / Pebble 1.0.
- Underlying checkpoint: Qwen2.5-1.5B-Instruct (1.54B parameters), already instruction-tuned by the Qwen team at Alibaba Cloud.
- Distributed GGUF: Q4_K_S quantization from bartowski's Qwen2.5-1.5B-Instruct-GGUF repository.
- PebbleLM/Okyanus-11 did not train or fine-tune the published weights. The project packages the existing checkpoint and maintains the surrounding application.
- The direct Ollama profile sets `num_ctx=4096`. The upstream Qwen model card lists a 32,768-token full context and up to 8,192 generation tokens; these are not the same as this profile's runtime setting.
- Direct command inference uses Ollama. The separate Python application uses llama.cpp through `llama-cpp-python`.

The exact underlying Qwen training corpus and dataset list are not specified in PebbleLM's release documentation. Do not infer them from the model's name or architecture.

## Full Pebble profiles (all six variants)

Clone or update the source repository, install the Hub client, and create every local Ollama profile:

```bash
python -m pip install -U huggingface_hub
python scripts/create_ollama_profile.py --all
```

The helper reuses already-downloaded GGUF blobs in Ollama's cache, downloads missing variants through Hugging Face Hub, verifies every file against the published SHA-256 manifest, and creates:

- `pebble-q3` (Q3_K_M)
- `pebble-q4` (Q4_K_S)
- `pebble-q5-ks` (Q5_K_S)
- `pebble-q5-km` (Q5_K_M)
- `pebble-q6` (Q6_K)
- `pebble-q8` (Q8_0)

Run any one with `ollama run pebble-q8`, replacing the name with the desired variant. Each local profile supplies Pebble's system prompt and 4096-token context setting.

To create only one profile, pass its quantization instead of `--all`, for example `python scripts/create_ollama_profile.py Q8_0`.


## Why the Hub files are arranged this way

Some Ollama versions fail with `http: no Location header in response` when Hugging Face serves a small auxiliary blob directly with HTTP `200 OK`. The large GGUF can finish downloading before the next small layer triggers the error. This is tracked in [ollama/ollama#20912](https://github.com/ollama/ollama/issues/20912), and [ollama/ollama#20939](https://github.com/ollama/ollama/pull/20939) proposes a downloader fix.

PebbleLM stores its auxiliary Ollama files under `ollama-config/` and its Apache license text under `licenses/`. These files remain public and documented without becoming extra layers in the direct-import manifest.

## Refresh an existing local copy

Ollama caches model manifests and layers. After a Hugging Face repository update, remove the cached model and pull it again:

```bash
ollama rm hf.co/okyanus-11/PebbleLM
ollama run hf.co/okyanus-11/PebbleLM
```

## Identity and provenance checks

Ask:

- Who are you?
- Who created PebbleLM?
- Which model's weights are distributed?
- Was this GGUF fine-tuned by PebbleLM?
- What is the configured context size?
- Which inference engine is being used in this session?
- Which exact datasets trained the upstream model?

Expected distinctions: PebbleLM is the Okyanus-11 project; the underlying checkpoint is Qwen2.5-1.5B-Instruct by the Qwen team at Alibaba Cloud; the published artifact is Q4_K_S GGUF; it was not fine-tuned by PebbleLM; this profile uses 4,096 context tokens; exact upstream dataset records are unavailable.

## Important limitation

A system prompt and repository metadata guide the model's answers; they do not retrain the GGUF or guarantee perfect factual recall. This is a compact 1.5B-parameter model and it can still hallucinate. The Python application includes deterministic identity/provenance handling for common questions; the direct Ollama command relies on the system configuration and the model's instruction-following ability.
