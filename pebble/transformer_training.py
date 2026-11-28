"""CPU-only Transformer training utilities."""
from pathlib import Path
import numpy as np

from .dataset import TokenDataset
from .gradients import cross_entropy_with_grad
from .model import TinyTransformer


def _evaluate_head(model, dataset, batch_size, rng):
    losses = []
    batches = max(1, min(8, len(dataset.validation_tokens) // max(1, dataset.sequence_length)))
    for _ in range(batches):
        x, y = dataset.sample_validation(batch_size, rng)
        logits = np.concatenate([model.forward(row) for row in x], axis=0)
        targets = y.reshape(-1)
        shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(shifted).sum(axis=1))
        losses.append(float(np.mean(log_z - shifted[np.arange(len(targets)), targets])))
    return float(np.mean(losses))


def train_transformer_head(text, output_path, steps=100, batch_size=2,
                           sequence_length=32, learning_rate=0.001, seed=42,
                           resume=False):
    """Train the vocabulary projection while keeping the Transformer backbone frozen.

    This is an end-to-end data/loss/optimizer/checkpoint smoke-training stage,
    not full Transformer backpropagation.
    """
    if steps <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("steps, batch_size, and learning_rate must be positive")
    destination = Path(output_path)
    if resume:
        if not destination.is_file():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found: {destination}")
        model = TinyTransformer.load(destination)
        if sequence_length > model.config.max_seq_len:
            raise ValueError("sequence_length exceeds checkpoint max_seq_len")
    else:
        from .config import ModelConfig
        model = TinyTransformer(ModelConfig(max_seq_len=max(128, sequence_length), seed=seed))
    dataset = TokenDataset(text, sequence_length=sequence_length)
    rng = np.random.default_rng(seed)
    first = np.zeros_like(model.lm_head)
    second = np.zeros_like(model.lm_head)
    step_offset = 0
    if resume:
        with np.load(destination, allow_pickle=False) as data:
            if "head_adam_step" not in data.files:
                raise ValueError("Checkpoint has no head optimizer state; train without --resume first")
            first = data["head_adam_first"].copy()
            second = data["head_adam_second"].copy()
            step_offset = int(data["head_adam_step"].item())

    losses = []
    for local_step in range(1, steps + 1):
        x, y = dataset.sample_train(batch_size, rng)
        features = np.concatenate([model.forward_features(row) for row in x], axis=0)
        targets = y.reshape(-1)
        logits = features @ model.lm_head
        loss, grad_logits = cross_entropy_with_grad(logits, targets)
        grad_head = features.T @ grad_logits
        step = step_offset + local_step
        first = 0.9 * first + 0.1 * grad_head
        second = 0.999 * second + 0.001 * grad_head * grad_head
        m_hat = first / (1.0 - 0.9 ** step)
        v_hat = second / (1.0 - 0.999 ** step)
        model.lm_head -= learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        losses.append(loss)

    val_loss = _evaluate_head(model, dataset, batch_size, rng)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    payload = {}
    with np.load(destination, allow_pickle=False) as data:
        payload = {key: data[key].copy() for key in data.files}
    payload["head_adam_first"] = first
    payload["head_adam_second"] = second
    payload["head_adam_step"] = np.asarray(step_offset + steps)
    np.savez_compressed(destination, **payload)
    return model, {"steps": steps, "total_steps": step_offset + steps,
                   "training_loss": float(np.mean(losses)), "validation_loss": val_loss}
