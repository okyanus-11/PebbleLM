
def _utf8_allowed_tokens(generated_ids):
    """Return byte-token IDs that can continue a valid UTF-8 stream."""
    data = bytes(token for token in generated_ids if 0 <= token <= 255)
    if not data:
        return list(range(0x00, 0x80)) + list(range(0xC2, 0xF5))

    # Find the final code point's leading byte and count its continuation bytes.
    index = len(data) - 1
    while index >= 0 and 0x80 <= data[index] <= 0xBF:
        index -= 1
    if index < 0:
        return list(range(0x00, 0x80)) + list(range(0xC2, 0xF5))

    lead = data[index]
    tail = data[index + 1:]
    if lead < 0x80 or lead > 0xF4:
        return list(range(0x00, 0x80)) + list(range(0xC2, 0xF5))

    expected = 1 if 0xC2 <= lead <= 0xDF else 2 if 0xE0 <= lead <= 0xEF else 3 if 0xF0 <= lead <= 0xF4 else 0
    if len(tail) >= expected:
        return list(range(0x00, 0x80)) + list(range(0xC2, 0xF5))

    low, high = 0x80, 0xBF
    if not tail:
        if lead == 0xE0:
            low = 0xA0
        elif lead == 0xED:
            high = 0x9F
        elif lead == 0xF0:
            low = 0x90
        elif lead == 0xF4:
            high = 0x8F
    return list(range(low, high + 1))


"""Autoregressive sampling helpers for the NumPy Transformer."""
import numpy as np
from .model import TinyTransformer
from .tokenizer import BOS, EOS, PAD


def generate(model: TinyTransformer, prompt_ids, max_new_tokens=40,
             temperature=0.8, top_k=40, seed=None, top_p=1.0,
             repetition_penalty=1.0, valid_utf8=True):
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

        if valid_utf8:
            allowed = _utf8_allowed_tokens(result)
            disallowed = np.ones(256, dtype=bool)
            disallowed[allowed] = False
            logits[:256][disallowed] = -np.inf

            # EOS may only end a complete UTF-8 stream.
            raw_bytes = bytes(token for token in result if 0 <= token <= 255)
            try:
                raw_bytes.decode("utf-8", errors="strict")
                incomplete_utf8 = False
            except UnicodeDecodeError as exc:
                incomplete_utf8 = (
                    exc.reason == "unexpected end of data"
                    and exc.end == len(raw_bytes)
                )
            if incomplete_utf8:
                logits[EOS] = -np.inf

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
