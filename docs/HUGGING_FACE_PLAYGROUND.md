# Hugging Face Playground deployment

The browser demo lives in `spaces/pebblelm-showcase/` and deploys to:

https://huggingface.co/spaces/okyanus-11/PebbleLM-Showcase

## What the demo runs

The published `okyanus-11/PebbleLM` model repository contains a Q4_K_S GGUF file. The Space uses the matching upstream `Qwen/Qwen2.5-1.5B-Instruct` Transformers checkpoint in BF16 on ZeroGPU. If the Space is on CPU Basic hardware, the app automatically falls back to float32 CPU inference. This is deliberate: Transformers does not load the published GGUF directly. The app and model card state this distinction so the demo does not misrepresent the artifact.

## One-time deployment setup

1. Create a Hugging Face access token with write access to the `PebbleLM-Showcase` Space. Do not put the token in source code or commit it.
2. In GitHub, open **okyanus-11/PebbleLM → Settings → Secrets and variables → Actions**.
3. Create a repository secret named `HF_TOKEN` and paste the token value there.
4. Open **Actions → Deploy PebbleLM Playground to Hugging Face → Run workflow**.

After setup, pushes to `main` that change files under `spaces/pebblelm-showcase/` automatically redeploy the Space. If `HF_TOKEN` is absent, the workflow exits successfully with a warning and skips deployment.

## Hosting requirements

The workflow attempts to select Hugging Face ZeroGPU (`zero-a10g`). Free personal accounts can host up to two ZeroGPU Spaces when the account is in good standing, has a verified email, and is more than 30 days old. ZeroGPU hosting is Gradio-only. See the [official ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu).

The model loads at Space startup. Generation runs on the allocated GPU when ZeroGPU is enabled, or on CPU if the Space is configured for CPU Basic. Visitors use their own ZeroGPU daily quota. The Space does not need a private model token because the upstream Qwen model is public.
