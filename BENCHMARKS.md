# PebbleLM Benchmarks

This file tracks published evaluations of `okyanus-11/PebbleLM`. Results are recorded with their evaluation configuration so future measurements can be compared responsibly.

## Completed evaluations

### ARC-Challenge

| Field | Result |
|---|---|
| Score | **44.5% accuracy** |
| Samples | 1,172 |
| Evaluation date | December 21, 2026 |
| Platform | WeightForge |
| Hardware | NVIDIA RTX PRO 4000 Blackwell |
| Settings fingerprint | `1e30d145c9f14e1c` |
| Reasoning control | None |
| Full report | [WeightForge report](https://weightforge.ai/r/j5k-esygwxuiWzaojIoCcQ) |

The settings fingerprint identifies the model-free evaluation settings. Matching fingerprints are needed when comparing results across models.

## Planned evaluations

| Benchmark / comparison | Status |
|---|---|
| ARC-Challenge | Completed |
| HellaSwag | Pending |
| PIQA | Not yet evaluated on this platform |
| WinoGrande | Not yet evaluated on this platform |
| Qwen2.5-1.5B-Instruct baseline comparison | Pending |

## Comparison requirements

For a meaningful comparison against the upstream `Qwen2.5-1.5B-Instruct` model:

1. Evaluate both models on the same benchmark.
2. Use matching evaluation settings and verify the settings fingerprints.
3. Pin both Hugging Face models to exact revisions/commit hashes.
4. Record sample counts, scores, hardware, date, and any evaluation warnings.
5. Report the result as a comparison only after both runs complete.

## Interpretation

The 44.5% ARC-Challenge result is an initial baseline. It does not establish that PebbleLM outperforms its upstream model. That conclusion requires a controlled evaluation of the base model under matching settings.
