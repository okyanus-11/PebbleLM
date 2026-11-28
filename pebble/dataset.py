"""Contiguous byte-token windows for CPU-friendly causal language-model training."""
import numpy as np

from .tokenizer import BOS, EOS


class TokenDataset:
    """A deterministic train/validation split with randomly sampled training windows."""

    def __init__(self, text, sequence_length=64, validation_fraction=0.1):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Corpus text is empty")
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if not 0.0 < validation_fraction < 1.0:
            raise ValueError("validation_fraction must be between 0 and 1")

        raw_bytes = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        encoded = np.empty(raw_bytes.size + 2, dtype=np.int32)
        encoded[0] = BOS
        encoded[1:-1] = raw_bytes
        encoded[-1] = EOS
        minimum_window = sequence_length + 1
        if len(encoded) < 2 * minimum_window:
            raise ValueError(
                "Corpus is too short to provide separate training and validation windows "
                f"of length {sequence_length}"
            )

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

    def iter_validation(self, batch_size=1, max_batches=32):
        """Yield deterministic, non-overlapping validation windows.

        A final window is included even when the validation length is not an
        exact multiple of the sequence length. The cap bounds evaluation cost.
        """
        if batch_size <= 0 or max_batches <= 0:
            raise ValueError("batch_size and max_batches must be positive")
        last_start = len(self.validation_tokens) - self.sequence_length - 1
        if last_start < 0:
            raise ValueError("Validation split is too short for sequence_length")
        starts = list(range(0, last_start + 1, self.sequence_length))
        if starts[-1] != last_start:
            starts.append(last_start)
        starts = starts[:batch_size * max_batches]
        for offset in range(0, len(starts), batch_size):
            selected = starts[offset:offset + batch_size]
            x = np.stack([
                self.validation_tokens[i:i + self.sequence_length] for i in selected
            ])
            y = np.stack([
                self.validation_tokens[i + 1:i + self.sequence_length + 1]
                for i in selected
            ])
            yield x, y
