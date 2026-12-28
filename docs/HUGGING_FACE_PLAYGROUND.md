# Hugging Face Showcase deployment

The showcase is a **Static HTML Space** at:

https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase

## Why the showcase is static

The earlier Gradio chat deployment required hosted inference hardware. Hugging Face rejected both ZeroGPU and CPU Basic hardware changes for this account with HTTP 402 billing responses. This project now uses the Static Spaces SDK.

Static Spaces serve HTML without running compute and are free to host. The page is a download catalog, not an online inference service. Visitors select one of six GGUF variants and download the corresponding file directly from the public model repository.

Official documentation: https://huggingface.co/docs/hub/spaces-sdks-static

## Files

- `spaces/pebblelm-showcase/README.md`: Space metadata; `sdk: static`, `app_file: index.html`.
- `spaces/pebblelm-showcase/index.html`: responsive catalog and six-variant download selector.
- The old Gradio source files may remain in the repository for reference, but they are not used by the static Space.

## Deployment

A GitHub Actions workflow deploys the Space when files under `spaces/pebblelm-showcase/` change.

1. Store a Hugging Face write token as the GitHub Actions repository secret `HF_TOKEN`.
2. Push a change to the Space source directory on `main`.
3. Check **Actions → Deploy PebbleLM Playground to Hugging Face**.
4. Open the Space and verify that the static catalog loads and each download link points to the expected model file.

No hardware tier is assigned, no model is loaded at startup, and no runtime secrets are required by the static page.

## Model provenance

The six GGUF files are quantizations of the same Qwen2.5-1.5B-Instruct weights. The five additional quantizations were generated from the upstream BF16 checkpoint. They are not separately trained or fine-tuned PebbleLM models. See `huggingface/README.md` and `THIRD_PARTY_NOTICES.md`.
