"""Deterministic held-out-corpus metrics for local Transformer checkpoints."""
import math
import numpy as np
from .tokenizer import BOS, EOS, ByteTokenizer


def evaluate_model(model, text, sequence_length=None):
    """Evaluate next-byte cross-entropy, perplexity, and bits per byte.

    The supplied text is treated as evaluation data, not split or shuffled.
    Every next-token target is counted exactly once.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Evaluation text is empty")
    limit = model.config.max_seq_len
    length = limit if sequence_length is None else int(sequence_length)
    if length <= 0 or length > limit:
        raise ValueError("sequence_length must be between 1 and the model context limit")

    tokens = np.asarray(
        [BOS, *ByteTokenizer().encode(text), EOS], dtype=np.int64
    )
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(tokens) - 1, length):
        end = min(start + length, len(tokens) - 1)
        inputs = tokens[start:end]
        targets = tokens[start + 1:end + 1]
        if not len(targets):
            continue
        logits = np.asarray(model.forward(inputs), dtype=np.float64)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_partition = np.log(np.exp(shifted).sum(axis=1))
        losses = log_partition - shifted[np.arange(len(targets)), targets]
        total_loss += float(np.sum(losses))
        total_tokens += len(targets)

    if total_tokens == 0:
        raise ValueError("Evaluation corpus contains no prediction targets")
    mean_loss = total_loss / total_tokens
    perplexity = math.exp(mean_loss) if mean_loss < 709 else float("inf")
    return {
        "tokens": total_tokens,
        "loss": mean_loss,
        "perplexity": perplexity,
        "bits_per_token": mean_loss / math.log(2.0),
    }
