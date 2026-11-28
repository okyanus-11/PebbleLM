"""A tiny trainable byte-level bigram language model.

This is a compact statistical baseline, not the Transformer. It learns
next-byte probabilities from local text and stores a small count matrix.
"""
from pathlib import Path
import numpy as np

from .tokenizer import BOS, EOS, PAD, ByteTokenizer


class BigramLanguageModel:
    def __init__(self, counts=None, smoothing=0.0):
        if smoothing < 0:
            raise ValueError("smoothing cannot be negative")
        self.smoothing = float(smoothing)
        self.counts = (np.zeros((259, 259), dtype=np.uint32) if counts is None
                       else np.asarray(counts, dtype=np.uint32))
        if self.counts.shape != (259, 259):
            raise ValueError("counts must have shape (259, 259)")

    def train_text(self, text):
        ids = ByteTokenizer().encode(text, add_bos=True, add_eos=True)
        if len(ids) < 2:
            return 0
        pairs = np.asarray(ids, dtype=np.int64)
        np.add.at(self.counts, (pairs[:-1], pairs[1:]), 1)
        return len(ids) - 1

    def probabilities(self, previous_id):
        previous_id = int(previous_id)
        if not 0 <= previous_id < 259:
            raise ValueError("Token ID outside vocabulary")
        row = self.counts[previous_id].astype(np.float64)
        row[[BOS, PAD]] = 0
        observed = row > 0
        if observed.any():
            # Smooth only transitions actually seen in the corpus. Adding
            # probability to all 259 tokens creates random binary noise.
            row[observed] += self.smoothing
        else:
            # Unknown context: back off to the corpus-wide next-byte counts.
            row = self.counts.sum(axis=0, dtype=np.uint64).astype(np.float64)
            row[[BOS, PAD]] = 0
        total = row.sum()
        if total == 0:
            row[:] = 0
            row[EOS] = 1
            return row
        return row / total

    def next_token(self, previous_id, rng):
        return int(rng.choice(259, p=self.probabilities(previous_id)))

    def generate(self, prompt_ids, max_new_tokens=100, seed=None):
        if not prompt_ids:
            raise ValueError("prompt_ids cannot be empty")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        rng = np.random.default_rng(seed)
        result = list(map(int, prompt_ids))
        for _ in range(max_new_tokens):
            token = self.next_token(result[-1], rng)
            if token == EOS:
                break
            result.append(token)
        return result

    def perplexity(self, text):
        ids = ByteTokenizer().encode(text, add_bos=True, add_eos=True)
        if len(ids) < 2:
            return float("nan")
        losses = []
        for previous, target in zip(ids[:-1], ids[1:]):
            probability = self.probabilities(previous)[target]
            losses.append(-np.log(max(probability, 1e-300)))
        return float(np.exp(np.mean(losses)))

    def save(self, path):
        np.savez_compressed(path, model_type=np.asarray("bigram"),
                            counts=self.counts, smoothing=np.asarray(self.smoothing))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["counts"], float(data["smoothing"]))
