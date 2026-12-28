#!/usr/bin/env python3
"""Verify every expected GGUF and Ollama config in the public Hugging Face repo."""

from __future__ import annotations

import re
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "okyanus-11/PebbleLM"

EXPECTED_GGUF = {
    "pebble1.0.gguf",
    "quantizations/pebble1.0-Q3_K_M.gguf",
    "quantizations/pebble1.0-Q5_K_S.gguf",
    "quantizations/pebble1.0-Q5_K_M.gguf",
    "quantizations/pebble1.0-Q6_K.gguf",
    "quantizations/pebble1.0-Q8_0.gguf",
}
EXPECTED_CHECKSUM_NAMES = {Path(name).name for name in EXPECTED_GGUF}
EXPECTED_RUNTIME_FILES = {"ollama-config/system", "ollama-config/template", "ollama-config/params"}
EXPECTED_LICENSE_FILE = "licenses/LICENSE-Apache-2.0.txt"
FORBIDDEN_OLLAMA_ROOT_LAYERS = {"LICENSE", "system", "template", "params"}
EXPECTED_RELEASE_DOCS = {
    "quantizations/README.md",
    "quantizations/SHA256SUMS.txt",
}


def main() -> None:
    api = HfApi()
    api.whoami()
    files = set(api.list_repo_files(repo_id=REPO_ID, repo_type="model"))

    missing = (
        EXPECTED_GGUF | EXPECTED_RUNTIME_FILES | EXPECTED_RELEASE_DOCS | {EXPECTED_LICENSE_FILE}
    ) - files
    if missing:
        raise SystemExit(f"Missing Hugging Face release files: {sorted(missing)}")

    unexpected_root_layers = FORBIDDEN_OLLAMA_ROOT_LAYERS & files
    if unexpected_root_layers:
        raise SystemExit(
            "Auxiliary files must stay out of the direct Ollama manifest root: "
            f"{sorted(unexpected_root_layers)}"
        )

    actual_gguf = {name for name in files if name.lower().endswith(".gguf")}
    if actual_gguf != EXPECTED_GGUF:
        raise SystemExit(
            "Unexpected GGUF inventory. "
            f"Expected {sorted(EXPECTED_GGUF)}, found {sorted(actual_gguf)}"
        )

    manifest_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename="quantizations/SHA256SUMS.txt",
            repo_type="model",
            local_dir=".hf-release-verify",
        )
    )
    entries: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64})\s+(.+)", line)
        if not match:
            raise SystemExit(f"Malformed SHA-256 manifest entry: {line!r}")
        entries[match.group(2)] = match.group(1).lower()

    if set(entries) != EXPECTED_CHECKSUM_NAMES:
        raise SystemExit(
            "The Hugging Face checksum manifest does not contain exactly six "
            f"GGUF entries: {sorted(entries)}"
        )

    for name, digest in sorted(entries.items()):
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise SystemExit(f"Invalid SHA-256 value for {name}: {digest}")
        print(f"VERIFIED SHA256 entry: {name} {digest}")

    for name in sorted(EXPECTED_GGUF | EXPECTED_RUNTIME_FILES | EXPECTED_RELEASE_DOCS | {EXPECTED_LICENSE_FILE}):
        print(f"VERIFIED https://huggingface.co/{REPO_ID}/blob/main/{name}")

    print(
        "Hugging Face release inventory is complete: six GGUFs, six checksums, "
        "nested Ollama profile files, retained upstream license text, and quantization docs; no root-level auxiliary layers."
    )


if __name__ == "__main__":
    main()
