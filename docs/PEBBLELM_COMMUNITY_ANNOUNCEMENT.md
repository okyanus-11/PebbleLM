# PebbleLM: a CPU-friendly local assistant and model-lab project

Hi everyone! I'm sharing PebbleLM, an open-source project I've been building to explore local AI and practical machine-learning tooling.

PebbleLM includes a CPU-oriented terminal assistant with local memory and document retrieval, plus a separate educational NumPy Transformer implementation for experimenting with training and evaluation.

The default downloadable chat model, Pebble 1.0, is a Q4_K_S quantization of Qwen2.5-1.5B-Instruct. It is not a model trained or fine-tuned from scratch by this project; the model card documents the upstream weights and attribution.

**Links**
- Model: https://huggingface.co/okyanus-11/PebbleLM
- Project showcase: https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase
- Source code: https://github.com/okyanus-11/PebbleLM
- Evaluation prompt set: https://huggingface.co/datasets/okyanus-11/PebbleLM-Eval
- External ARC-Challenge report: https://weightforge.ai/r/j5k-esygwxuiWzaojIoCcQ

The initial external ARC-Challenge result was 44.5% across 1,172 samples. A controlled comparison with the upstream checkpoint is still pending, so I am not presenting this as evidence of superiority.

I'd especially appreciate independent feedback on installation, CPU performance, response quality, documentation, and bugs. Please include your hardware, operating system, runtime, and exact steps when reporting a problem. Please don't post private prompts or personal information.

Thanks for taking a look!
