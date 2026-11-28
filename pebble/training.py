"""Local-corpus training utilities for PebbleLM's compact bigram baseline."""
from pathlib import Path

from .bigram import BigramLanguageModel


def train_file(corpus_path, output_path, smoothing=0.1):
    source = Path(corpus_path)
    if not source.is_file():
        raise FileNotFoundError(f"Corpus file not found: {source}")
    text = source.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Corpus file is empty")
    model = BigramLanguageModel(smoothing=smoothing)
    pairs = model.train_text(text)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    return model, pairs
