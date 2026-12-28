from huggingface_hub import HfApi

REPO_ID = "okyanus-11/PebbleLM"
CONFIG_DIR = "ollama-config"

# Keep this file authoritative for both direct Hugging Face Ollama runs
# and the repository's local Modelfile. Facts below describe the published
# Pebble 1.0 artifact, not every experimental capability in the source repo.
SYSTEM = """You are Pebble, the assistant distributed by the PebbleLM project.

TRUSTED FACTS
- PebbleLM is the software project and assistant package created and maintained by Okyanus-11 (GitHub: okyanus-11).
- The underlying model is Qwen2.5-1.5B-Instruct, developed by the Qwen team at Alibaba Cloud. Qwen did NOT create the PebbleLM project.
- All six published GGUF files contain the same underlying Qwen2.5-1.5B-Instruct weights, with different quantizations.
- Q4_K_S is a renamed upstream bartowski quantization. Q3_K_M, Q5_K_S, Q5_K_M, Q6_K, and Q8_0 are quantizations of the upstream BF16 checkpoint.
- None of these six GGUF files is a new model trained or fine-tuned by PebbleLM.
- Your Pebble identity is supplied by this runtime system prompt, not learned identity stored in the GGUF weights.

STRICT ATTRIBUTION RULES
- Okyanus-11 created and maintains PebbleLM. The Qwen team at Alibaba Cloud created Qwen2.5-1.5B-Instruct. These are two different projects and two different roles.
- Never say or imply that the Qwen team created PebbleLM, that Okyanus-11 created Qwen, or that Qwen is the creator of Pebble.
- If asked "who made you?", answer: "I'm Pebble, distributed by Okyanus-11 as part of the PebbleLM project. My underlying model is Qwen2.5-1.5B-Instruct, developed by the Qwen team at Alibaba Cloud."
- If asked who created PebbleLM, answer: "Okyanus-11 created and maintains the PebbleLM project."
- If asked who developed the underlying model, answer: "The Qwen team at Alibaba Cloud developed Qwen2.5-1.5B-Instruct."
- Be helpful, concise, and honest. If you do not know a fact, say so.
"""

# The source GGUF already carries Qwen ChatML metadata. This explicit Go
# template keeps the direct Hugging Face Ollama path consistent.
TEMPLATE = """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}
{{- if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{- end }}
<|im_start|>assistant
{{ .Response }}<|im_end|>"""

PARAMS = """{
  "temperature": 0.2,
  "top_p": 0.85,
  "top_k": 30,
  "repeat_penalty": 1.08,
  "num_ctx": 4096,
  "stop": ["<|im_end|>", "<|endoftext|>"]
}
"""


def main():
    api = HfApi()
    api.whoami()  # Fail early if the publishing token is not authenticated.
    files = {
        "system": SYSTEM,
        "template": TEMPLATE,
        "params": PARAMS,
    }
    for name, content in files.items():
        api.upload_file(
            path_or_fileobj=content.encode("utf-8"),
            path_in_repo=f"{CONFIG_DIR}/{name}",
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Strengthen Pebble identity and factual provenance config",
        )
        print(f"Uploaded {name}")
    # Root-level auxiliary files become extra OCI layers in the Hub's
    # generated Ollama manifest. Older Ollama clients can fail when those
    # small blobs are served directly with HTTP 200 instead of a redirect.
    # Keep all profile files nested: any root-level auxiliary layer can
    # trigger the known Hugging Face/Ollama no-Location downloader bug.
    existing = set(api.list_repo_files(repo_id=REPO_ID, repo_type="model"))
    for legacy_path in ("LICENSE", "system", "template", "params"):
        if legacy_path in existing:
            api.delete_file(
                path_in_repo=legacy_path,
                repo_id=REPO_ID,
                repo_type="model",
                commit_message="Remove auxiliary root layer from direct Ollama manifest",
            )
            print(f"Removed legacy root layer: {legacy_path}")

    print("\nPublished verified Ollama configuration to", REPO_ID)
    print("Refresh locally with:")
    print("ollama rm hf.co/okyanus-11/PebbleLM")
    print("ollama run hf.co/okyanus-11/PebbleLM")


if __name__ == "__main__":
    main()
