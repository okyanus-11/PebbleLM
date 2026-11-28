"""Contiguous byte-token windows for CPU-friendly causal language-model training."""
import numpy as np

from .tokenizer import ByteTokenizer, BOS, EOS


class TokenDataset:
    """A deterministic train/validation split with randomly sampled next-token windows."""

    def __init__(self, text, sequence_length=64, validation_fraction=0.1):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Corpus text is empty")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1")

        encoded = np.asarray(
            [BOS, *ByteTokenizer().encode(text), EOS], dtype=np.int64
        )
        minimum_window = sequence_length + 1
        if len(encoded) < 2 * minimum_window:
            raise ValueError(
                "Corpus is too short to provide separate training and validation windows "
                f"of length {sequence_length}"
            )

        # Always reserve at least one complete validation window. Tiny smoke-test
        # corpora often cannot spare the default 10%, so expand validation as needed.
        validation_size = max(
            minimum_window, int(round(len(encoded) * validation_fraction))
        )
        validation_size = min(validation_size, len(encoded) - minimum_window + 1)
        split = len(encoded) - validation_size + 1
        self.train_tokens = encoded[:split]
        self.validation_tokens = encoded[split - 1:]
        self.sequence_length = int(sequence_length)

    def _sample(self, tokens, batch_size, rng):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        max_start = len(tokens) - self.sequence_length - 1
        if max_start < 0:
            raise ValueError("Token split is too short for sequence_length")
        starts = rng.integers(0, max_start + 1, size=batch_size)
        x = np.stack([tokens[i:i + self.sequence_length] for i in starts])
        y = np.stack([tokens[i + 1:i + self.sequence_length + 1] for i in starts])
        return x, y

    def sample_train(self, batch_size, rng=None):
        return self._sample(self.train_tokens, batch_size, rng or np.random.default_rng())

    def sample_validation(self, batch_size, rng=None):
        return self._sample(
            self.validation_tokens, batch_size, rng or np.random.default_rng()
        )
