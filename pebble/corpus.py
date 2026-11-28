"""Recursive, duplicate-aware text corpus loading for local training."""
from hashlib import sha256
from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".text", ".log"}


def load_corpus(source):
    """Load one UTF-8 text file or recursively combine a directory of text files."""
    path = Path(source).expanduser()
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(
            (p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_EXTENSIONS),
            key=lambda p: p.as_posix().casefold(),
        )
    else:
        raise FileNotFoundError("Corpus path does not exist: {}".format(path))

    documents, seen = [], set()
    duplicates = empty = 0
    for file_path in files:
        try:
            raw = file_path.read_bytes()
            text = raw.decode("utf-8-sig").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError("Cannot read UTF-8 corpus file {}: {}".format(file_path, exc)) from exc
        if not text:
            empty += 1
            continue
        digest = sha256(text.encode("utf-8")).digest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        documents.append(text)

    if not documents:
        raise ValueError("No non-empty UTF-8 text documents found in: {}".format(path))
    combined = "\n\n".join(documents)
    return combined, {
        "source_files": len(files), "documents": len(documents),
        "duplicate_files": duplicates, "empty_files": empty,
        "characters": len(combined), "utf8_bytes": len(combined.encode("utf-8")),
    }
