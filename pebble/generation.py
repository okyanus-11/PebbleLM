import numpy as np
from .model import TinyTransformer
from .tokenizer import EOS

def generate(model: TinyTransformer, prompt_ids, max_new_tokens=40, temperature=0.8, top_k=40, seed=None):
    if max_new_tokens < 0 or temperature < 0:
        raise ValueError("max_new_tokens and temperature must be non-negative")
    if not prompt_ids:
        raise ValueError("prompt_ids cannot be empty")
    rng = np.random.default_rng(seed)
    result = list(prompt_ids)
    for _ in range(max_new_tokens):
        logits = model.forward(result[-model.config.max_seq_len:])[-1].astype(np.float64)
        logits[EOS] = -np.inf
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
            token = int(rng.choice(logits.size, p=probs))
        result.append(token)
        if token == EOS: break
    return result
