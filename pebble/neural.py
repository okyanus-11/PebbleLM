"""A trainable, CPU-only neural bigram model used as a bridge to Transformer training."""
from pathlib import Path

import numpy as np


class NeuralBigram:
    """Predict the next byte from the previous token using a tiny embedding network."""

    def __init__(self, embedding_dim=32, seed=42):
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self.embedding_dim = int(embedding_dim)
        self.seed = int(seed)
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(embedding_dim)
        self.embedding = rng.normal(0, scale, (259, embedding_dim)).astype(np.float32)
        self.output = rng.normal(0, scale, (embedding_dim, 259)).astype(np.float32)
        self.bias = np.zeros(259, dtype=np.float32)

    def logits(self, previous_ids):
        ids = np.asarray(previous_ids, dtype=np.int64)
        if np.any(ids < 0) or np.any(ids >= 259):
            raise ValueError("token ID outside vocabulary")
        return self.embedding[ids] @ self.output + self.bias

    def save(self, path, optimizer_state=None):
        payload = {
            "model_type": np.asarray("neural_bigram"),
            "embedding_dim": np.asarray(self.embedding_dim),
            "seed": np.asarray(self.seed),
            "embedding": self.embedding,
            "output": self.output,
            "bias": self.bias,
        }
        if optimizer_state is not None:
            payload["optimizer_step"] = np.asarray(optimizer_state["step"])
            for i, value in enumerate(optimizer_state["first"]):
                payload[f"adam_first_{i}"] = value
            for i, value in enumerate(optimizer_state["second"]):
                payload[f"adam_second_{i}"] = value
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["model_type"].item()) != "neural_bigram":
                raise ValueError("not a PebbleLM neural bigram checkpoint")
            model = cls(int(data["embedding_dim"].item()), int(data["seed"].item()))
            model.embedding = data["embedding"].copy()
            model.output = data["output"].copy()
            model.bias = data["bias"].copy()
        return model

    def generate(self, prompt_ids, max_new_tokens=100, temperature=0.8, seed=None):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        tokens = list(map(int, prompt_ids))
        if not tokens:
            tokens = [256]
        rng = np.random.default_rng(seed)
        for _ in range(max_new_tokens):
            scores = self.logits([tokens[-1]])[0].astype(np.float64) / temperature
            scores[256] = -np.inf
            scores[258] = -np.inf
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= probs.sum()
            nxt = int(rng.choice(259, p=probs))
            if nxt == 257:
                break
            tokens.append(nxt)
        return tokens


def _cross_entropy(logits, targets):
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(targets)), targets].mean())


def train_neural_bigram(
    text,
    output_path,
    steps=1000,
    batch_size=64,
    embedding_dim=32,
    learning_rate=0.01,
    seed=42,
    resume=False,
):
    """Train with minibatch cross-entropy and Adam; optionally resume optimizer state."""
    if not text.strip():
        raise ValueError("Corpus text is empty")
    if steps <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("steps, batch_size, and learning_rate must be positive")

    raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
    sequence = np.concatenate(([256], raw, [257]))
    x_all, y_all = sequence[:-1], sequence[1:]
    if len(x_all) < 2:
        raise ValueError("Corpus needs at least two next-token examples")

    split = max(1, int(len(x_all) * 0.9))
    if split == len(x_all):
        split -= 1
    x_train, y_train = x_all[:split], y_all[:split]
    x_val, y_val = x_all[split:], y_all[split:]

    destination = Path(output_path)
    if resume:
        if not destination.is_file():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found: {destination}")
        model = NeuralBigram.load(destination)
        if model.embedding_dim != embedding_dim:
            raise ValueError("embedding_dim must match the checkpoint when resuming")
        with np.load(destination, allow_pickle=False) as data:
            if "optimizer_step" not in data.files:
                raise ValueError("Checkpoint has no Adam state; train it without --resume first")
            first = [data[f"adam_first_{i}"].copy() for i in range(3)]
            second = [data[f"adam_second_{i}"].copy() for i in range(3)]
            step_offset = int(data["optimizer_step"].item())
    else:
        model = NeuralBigram(embedding_dim=embedding_dim, seed=seed)
        first = [np.zeros_like(p) for p in (model.embedding, model.output, model.bias)]
        second = [np.zeros_like(p) for p in (model.embedding, model.output, model.bias)]
        step_offset = 0

    params = [model.embedding, model.output, model.bias]
    rng = np.random.default_rng(seed + step_offset + 1)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for local_step in range(1, steps + 1):
        step = step_offset + local_step
        indices = rng.integers(0, len(x_train), size=batch_size)
        xb, yb = x_train[indices], y_train[indices]
        hidden = model.embedding[xb]
        logits = hidden @ model.output + model.bias
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch_size), yb] -= 1.0
        probs /= batch_size

        grad_output = hidden.T @ probs
        grad_bias = probs.sum(axis=0)
        grad_hidden = probs @ model.output.T
        grad_embedding = np.zeros_like(model.embedding)
        np.add.at(grad_embedding, xb, grad_hidden)
        grads = [grad_embedding, grad_output, grad_bias]

        for i, (param, grad) in enumerate(zip(params, grads)):
            first[i] = beta1 * first[i] + (1 - beta1) * grad
            second[i] = beta2 * second[i] + (1 - beta2) * (grad * grad)
            m_hat = first[i] / (1 - beta1 ** step)
            v_hat = second[i] / (1 - beta2 ** step)
            param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

    train_loss = _cross_entropy(model.logits(x_train), y_train)
    val_loss = _cross_entropy(model.logits(x_val), y_val)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination, {"first": first, "second": second, "step": step_offset + steps})
    return model, {
        "steps": steps,
        "total_steps": step_offset + steps,
        "train_loss": train_loss,
        "validation_loss": val_loss,
    }
