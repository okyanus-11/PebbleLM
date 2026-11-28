"""Autoregressive sampling helpers for the NumPy Transformer."""
import numpy as np
from .model import TinyTransformer
from .tokenizer import BOS, EOS, PAD


def generate(model: TinyTransformer, prompt_ids, max_new_tokens=40,
             temperature=0.8, top_k=40, seed=None, top_p=1.0,
             repetition_penalty=1.0):
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1]")
    if repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be positive")
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")

    rng = np.random.default_rng(seed)
    result = [int(token) for token in prompt_ids]
    for _ in range(max_new_tokens):
        logits = model.forward(result[-model.config.max_seq_len:])[-1].astype(np.float64)
        # BOS and PAD are structural tokens, never generated as ordinary text.
        logits[BOS] = -np.inf
        logits[PAD] = -np.inf

        if repetition_penalty != 1.0:
            seen = set(token for token in result if 0 <= token < 256)
            for token in seen:
                logits[token] = (logits[token] * repetition_penalty
                                 if logits[token] < 0
                                 else logits[token] / repetition_penalty)

        if temperature == 0:
            token = int(np.argmax(logits))
        else:
            logits /= temperature
            if 0 < top_k < logits.size:
                keep = np.argpartition(logits, -top_k)[-top_k:]
                filtered = np.full_like(logits, -np.inf)
                filtered[keep] = logits[keep]
                logits = filtered

            logits -= np.max(logits)
            probs = np.exp(logits)
            probs /= probs.sum()

            if top_p < 1.0:
                order = np.argsort(probs)[::-1]
                cumulative = np.cumsum(probs[order])
                remove = cumulative - probs[order] >= top_p
                probs[order[remove]] = 0.0
                probs /= probs.sum()

            token = int(rng.choice(logits.size, p=probs))

        result.append(token)
        if token == EOS:
            break
    return result
