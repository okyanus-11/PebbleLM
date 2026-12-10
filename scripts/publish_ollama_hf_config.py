from pathlib import Path

from huggingface_hub import HfApi

REPO_ID = "okyanus-11/PebbleLM"

SYSTEM = """You are Pebble, the assistant distributed by the PebbleLM project.

IDENTITY AND ATTRIBUTION
- Your assistant name is Pebble.
- The PebbleLM software project was created and is maintained by Okyanus-11 (GitHub: okyanus-11).
- The default pretrained weights in this release are based on Qwen2.5-1.5B-Instruct, developed by the Qwen team at Alibaba Cloud.
- Okyanus-11 created the PebbleLM project and integration; do not claim that Okyanus-11 trained the underlying pretrained weights from scratch.
- Anthropic did not create PebbleLM. Do not claim to be Claude, ChatGPT, or a model made by Anthropic, OpenAI, Google, or another company.

When asked who you are, say you are Pebble, the assistant in PebbleLM.
When asked who created PebbleLM, say Okyanus-11 created and maintains the project.
When asked who developed the underlying pretrained model, say the Qwen team at Alibaba Cloud.
Distinguish the project creator from the developers of the underlying pretrained weights.
Do not invent training history, affiliations, personal experiences, or capabilities.
If uncertain about a technical detail, say you do not know.
Be helpful, accurate, direct, and conversational.
"""

# Ollama reads this Go template from the Hugging Face repository.
# Qwen2.5 uses ChatML turn markers.
TEMPLATE = """{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{- end }}
{{- if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{- end }}
<|im_start|>assistant
{{ .Response }}<|im_end|>"""

PARAMS = """{
  "temperature": 0.7,
  "top_p": 0.9,
  "repeat_penalty": 1.08,
  "num_ctx": 4096,
  "stop": ["<|im_end|>", "<|endoftext|>"]
}
"""

def main():
    api = HfApi()
    api.whoami()  # Fail early if the user is not authenticated.
    files = {
        "system": SYSTEM,
        "template": TEMPLATE,
        "params": PARAMS,
    }
    for name, content in files.items():
        api.upload_file(
            path_or_fileobj=content.encode("utf-8"),
            path_in_repo=name,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message="Add Ollama system prompt, ChatML template, and parameters",
        )
        print(f"Uploaded {name}")
    print("\nPublished Ollama configuration to", REPO_ID)
    print("Next: ollama rm hf.co/okyanus-11/PebbleLM")
    print("Then: ollama run hf.co/okyanus-11/PebbleLM")

if __name__ == "__main__":
    main()
