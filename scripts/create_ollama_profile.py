#!/usr/bin/env python3
"""Download, checksum, and import PebbleLM GGUF quantizations into Ollama."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError as exc:
    raise SystemExit(
        "Install the Hugging Face Hub client first: "
        "python -m pip install -U huggingface_hub"
    ) from exc

REPO_ID = "okyanus-11/PebbleLM"

VARIANTS = {
    "Q3_K_M": ("quantizations/pebble1.0-Q3_K_M.gguf", "pebble-q3"),
    "Q4_K_S": ("pebble1.0.gguf", "pebble-q4"),
    "Q5_K_S": ("quantizations/pebble1.0-Q5_K_S.gguf", "pebble-q5-ks"),
    "Q5_K_M": ("quantizations/pebble1.0-Q5_K_M.gguf", "pebble-q5-km"),
    "Q6_K": ("quantizations/pebble1.0-Q6_K.gguf", "pebble-q6"),
    "Q8_0": ("quantizations/pebble1.0-Q8_0.gguf", "pebble-q8"),
}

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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise SystemExit(f"Invalid SHA-256 manifest entry: {line!r}")
        entries[Path(parts[1]).name] = parts[0].lower()
    return entries


def import_variant(
    quantization: str,
    manifest: dict[str, str],
    download_dir: Path,
) -> None:
    filename, model_name = VARIANTS[quantization]
    expected_hash = manifest.get(Path(filename).name)
    if expected_hash is None:
        raise SystemExit(
            f"The published checksum manifest does not contain {Path(filename).name}."
        )

    cached_blob = (
        Path.home()
        / ".ollama"
        / "models"
        / "blobs"
        / f"sha256-{expected_hash}"
    )
    downloaded_file: Path | None = None
    if cached_blob.is_file():
        model_path = cached_blob
        print(f"\n[{quantization}] Reusing Ollama's cached GGUF blob.")
    else:
        downloaded_file = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                local_dir=str(download_dir),
            )
        )
        model_path = downloaded_file
        print(f"\n[{quantization}] Downloaded {filename} through Hugging Face Hub.")

    actual_hash = sha256_file(model_path)
    if actual_hash != expected_hash:
        raise SystemExit(
            f"SHA-256 mismatch for {model_path.name}: "
            f"expected {expected_hash}, received {actual_hash}"
        )
    print(f"[{quantization}] SHA-256 verified.")

    safe_name = model_name.replace("-", "_")
    modelfile_path = Path.home() / ".cache" / "pebblelm" / f"Modelfile.{safe_name}"
    modelfile_path.parent.mkdir(parents=True, exist_ok=True)
    modelfile_path.write_text(
        "\n".join(
            [
                f"FROM {model_path.resolve()}",
                "PARAMETER temperature 0.2",
                "PARAMETER top_p 0.85",
                "PARAMETER top_k 30",
                "PARAMETER repeat_penalty 1.08",
                "PARAMETER num_ctx 4096",
                "",
                'SYSTEM """',
                SYSTEM,
                '"""',
                "",
            ]
        ),
        encoding="utf-8",
    )

    subprocess.run(
        ["ollama", "create", model_name, "-f", str(modelfile_path)],
        check=True,
    )
    print(f"[{quantization}] Created {model_name}.")

    # Ollama now owns an imported copy. Remove the staging download to avoid
    # keeping a second multi-gigabyte copy beside Ollama's model store.
    if downloaded_file is not None:
        downloaded_file.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create local Pebble Ollama profiles with verified GGUF files."
    )
    parser.add_argument(
        "quantization",
        nargs="?",
        choices=sorted(VARIANTS),
        help="Create one profile (for example Q8_0).",
    )
    parser.add_argument(
        "--all",
        dest="all_variants",
        action="store_true",
        help="Create all six Pebble profiles.",
    )
    args = parser.parse_args()

    if args.all_variants and args.quantization:
        parser.error("Choose either --all or one quantization, not both.")
    if not args.all_variants and not args.quantization:
        parser.error("Choose one quantization or pass --all.")

    if shutil.which("ollama") is None:
        raise SystemExit(
            "Ollama CLI was not found. Install Ollama before running this helper."
        )

    selected = list(VARIANTS) if args.all_variants else [args.quantization]
    download_dir = Path("models/ollama")
    download_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename="quantizations/SHA256SUMS.txt",
            local_dir=str(download_dir),
        )
    )
    manifest = read_manifest(manifest_path)

    print(f"Preparing {len(selected)} Pebble profile(s).")
    print("Each imported model is verified against the public SHA-256 manifest.")
    for quantization in selected:
        import_variant(quantization, manifest, download_dir)

    print("\nPebble profiles ready:")
    for quantization in selected:
        model_name = VARIANTS[quantization][1]
        print(f"  ollama run {model_name}")


if __name__ == "__main__":
    main()
