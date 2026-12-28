#!/usr/bin/env python3
"""Verify the six GGUF files and Ollama config exist in the public HF repo."""

from __future__ import annotations

from huggingface_hub import HfApi

REPO_ID = "okyanus-11/PebbleLM"

EXPECTED_GGUF = {
    "pebble1.0.gguf",
    "quantizations/pebble1.0-Q3_K_M.gguf",
    "quantizations/pebble1.0-Q5_K_S.gguf",
    "quantizations/pebble1.0-Q5_K_M.gguf",
    "quantizations/pebble1.0-Q6_K.gguf",
    "quantizations/pebble1.0-Q8_0.gguf",
}
EXPECTED_RUNTIME_FILES = {"system", "template", "params"}

def main() -> None:
    api = HfApi()
    api.whoami()
    files = set(api.list_repo_files(repo_id=REPO_ID, repo_type="model"))

    missing = (EXPECTED_GGUF | EXPECTED_RUNTIME_FILES) - files
    if missing:
        raise SystemExit(f"Missing Hugging Face release files: {sorted(missing)}")

    actual_gguf = {name for name in files if name.lower().endswith(".gguf")}
    if actual_gguf != EXPECTED_GGUF:
        raise SystemExit(
            "Unexpected GGUF inventory. "
            f"Expected {sorted(EXPECTED_GGUF)}, found {sorted(actual_gguf)}"
        )

    for name in sorted(EXPECTED_GGUF | EXPECTED_RUNTIME_FILES):
        print(f"VERIFIED https://huggingface.co/{REPO_ID}/blob/main/{name}")

    print("Hugging Face release inventory is complete: six GGUFs and three Ollama config files.")


if __name__ == "__main__":
    main()
