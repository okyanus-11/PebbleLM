# Pebble 0.5B training and release guide

## What is being built

Pebble 0.5B is the first release with original Okyanus-11 fine-tuning weights. It uses Qwen2.5-0.5B-Instruct as its documented starting point and adds a PebbleLM LoRA adapter. This is a genuine fine-tune, not pretraining from scratch. The upstream base remains credited to Qwen.

## Data

- Training: `HuggingFaceH4/ultrachat_200k`, `train_sft` split, MIT license.
- Validation: the separate `test_sft` split.
- Project-specific examples: 12 owner-authored identity and behavior examples.
- The 20-prompt smoke-test set in `evaluation/prompts.jsonl` is excluded from training and validation.

The trainer streams the public dataset and collects only the requested sample count, rather than downloading the complete archive.

## Hardware and environment

Recommended initial environment: Python 3.12, PyTorch with CUDA, 4 GB or more VRAM, and 16 GB system RAM. On CUDA, training uses 4-bit NF4 QLoRA, gradient checkpointing, batch size 1, and gradient accumulation 8. On CPU, it uses float32 LoRA and will be much slower.

```bash
python -m pip install -e ".[finetune]"
python -m pebble train-pebble --device auto
```

If CUDA runs out of memory:

```bash
python -m pebble train-pebble --max-length 384 --max-train-samples 1000 --epochs 1
```

Training can take hours. Inspect the final JSON metadata and logs. A started run is not a completed model.

## Evaluation gate

Before calling the checkpoint a release candidate:

1. Confirm training completed without errors.
2. Record the exact base model revision, dataset, sample counts, seed, training loss, and held-out evaluation loss.
3. Generate outputs for every prompt in `evaluation/prompts.jsonl` using identical decoding settings for base and fine-tuned models.
4. Manually inspect factuality, instruction following, identity consistency, repetition, and regressions.
5. Run a broader independent benchmark if compute is available.
6. Do not claim a score improvement unless the comparison is controlled and reproducible.

A lower training loss alone does not prove better assistant quality.

## Merge and publish

```bash
python -m pebble merge-pebble
```

The result is saved under `models/pebble-0.5b-merged`. Keep the adapter and `pebble_training.json` as provenance artifacts.

GGUF conversion is separate and requires a compatible llama.cpp conversion toolchain. After conversion, test the GGUF in a clean Ollama installation and with PebbleLM's local runtime. Publish both the merged Transformers checkpoint and GGUF only after those checks pass.

## Attribution

- Base model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), Apache-2.0.
- SFT dataset: [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), MIT.
- Pebble adapter and project-specific examples: Okyanus-11, subject to the repository license.

Do not describe Qwen's base weights as created by Okyanus-11. Describe the new weights accurately as a PebbleLM fine-tune based on Qwen2.5-0.5B-Instruct.
