"""Local-corpus training utilities for PebbleLM's compact bigram baseline."""
from pathlib import Path

from .bigram import BigramLanguageModel
from .corpus import load_corpus


def train_file(corpus_path, output_path, smoothing=0.1):
    source = Path(corpus_path)
    text, _ = load_corpus(source)
    model = BigramLanguageModel(smoothing=smoothing)
    pairs = model.train_text(text)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    return model, pairs
