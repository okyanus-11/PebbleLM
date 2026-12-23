---
license: cc-by-4.0
task_categories:
  - text-generation
language:
  - en
tags:
  - evaluation
  - language-model-evaluation
  - pebblelm
size_categories:
  - n<1K
---

# PebbleLM Evaluation Prompts

A small, human-authored smoke-test set for trying language models and recording qualitative results. It contains 20 English prompts with reference answers and evaluation notes.

## Intended use

- Smoke-test instruction following, basic reasoning, factual recall, arithmetic, and simple coding.
- Compare model outputs using the same prompts and generation settings.
- Identify obvious regressions before running larger evaluations.

## Important limitations

This is **not** a standardized benchmark, a representative sample of real-world language use, or evidence of model quality. The prompts are a small convenience set written for the PebbleLM project. Results should not be compared with published benchmark scores such as ARC-Challenge. Do not treat reference answers as the only acceptable wording; evaluate semantic correctness.

The set does not contain training examples and should not be described as a training dataset.

## Format

prompts.jsonl contains one JSON object per line:

- id: stable example identifier
- category: broad capability area
- prompt: user prompt
- reference_answer: a concise expected answer
- evaluation_notes: points to check when reviewing an output

## Suggested reporting

Record the model revision, runtime, quantization, hardware, context length, generation settings, date, and all prompts used. Publish raw outputs as well as any aggregate score. For fair comparisons, use identical settings and disclose any exclusions.

## License

The prompts and reference answers are released under **CC BY 4.0**. Attribution: Okyanus-11, PebbleLM Evaluation Prompts.
