"""Memory-conscious full Transformer training using NumPy and Adam."""
import json
from pathlib import Path
import numpy as np
from .config import ModelConfig
from .dataset import TokenDataset
from .gradients import cross_entropy_with_grad
from .model import TinyTransformer
from .storage import atomic_savez


def _state_like(params):
    return {"token_embedding": np.zeros_like(params["token_embedding"]),
            "position_embedding": np.zeros_like(params["position_embedding"]),
            "lm_head": np.zeros_like(params["lm_head"]),
            "blocks": [{k: np.zeros_like(v) for k, v in b.items()} for b in params["blocks"]]}


def _accumulate(dst, src):
    for key in ("token_embedding", "position_embedding", "lm_head"):
        dst[key] += src[key]
    for db, sb in zip(dst["blocks"], src["blocks"]):
        for key in db:
            db[key] += sb[key]


def _all_arrays(state):
    yield state["token_embedding"]
    yield state["position_embedding"]
    yield state["lm_head"]
    for block in state["blocks"]:
        yield from block.values()


def _clip(state, limit):
    arrays = list(_all_arrays(state))
    norm = float(np.sqrt(sum(np.sum(a.astype(np.float64) ** 2) for a in arrays)))
    if limit > 0 and norm > limit:
        factor = limit / (norm + 1e-12)
        for array in arrays:
            array *= factor
    return norm


def _adam(params, grads, first, second, step, rate):
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for p, g, m, v in zip(_all_arrays(params), _all_arrays(grads),
                           _all_arrays(first), _all_arrays(second)):
        m *= beta1
        m += (1.0 - beta1) * g
        v *= beta2
        v += (1.0 - beta2) * g * g
        p -= rate * (m / (1.0 - beta1 ** step)) / (np.sqrt(v / (1.0 - beta2 ** step)) + eps)


def _evaluate(model, dataset, batch_size=1, max_batches=32):
    """Compute token-weighted validation loss over a deterministic held-out sample."""
    total_loss = 0.0
    total_tokens = 0
    for inputs, targets in dataset.iter_validation(batch_size, max_batches):
        for row, target in zip(inputs, targets):
            logits = model.forward(row).astype(np.float64)
            shifted = logits - logits.max(axis=1, keepdims=True)
            log_z = np.log(np.exp(shifted).sum(axis=1))
            losses = log_z - shifted[np.arange(len(target)), target]
            total_loss += float(losses.sum())
            total_tokens += len(target)
    if not total_tokens:
        raise ValueError("Validation split produced no evaluation tokens")
    return total_loss / total_tokens


def _adam_state_from_checkpoint(destination, params):
    first, second = _state_like(params), _state_like(params)
    with np.load(destination, allow_pickle=False) as data:
        if "full_adam_step" not in data.files:
            raise ValueError("Checkpoint lacks full Transformer optimizer state; omit --resume")
        step_offset = int(data["full_adam_step"].item())
        for label, state in (("first", first), ("second", second)):
            for key in ("token_embedding", "position_embedding", "lm_head"):
                state[key] = data[f"full_adam_{label}_{key}"].copy()
            for i, block in enumerate(state["blocks"]):
                for name in block:
                    block[name] = data[f"full_adam_{label}_block_{i}_{name}"].copy()
    return first, second, step_offset


def _save_training_checkpoint(model, destination, first, second, total_steps):
    payload = {
        "token_embedding": model.token_embedding,
        "position_embedding": model.position_embedding,
        "lm_head": model.lm_head,
        "config_json": np.asarray(json.dumps(model.config.__dict__)),
    }
    for i, block in enumerate(model.blocks):
        for name, value in block.items():
            payload[f"block_{i}_{name}"] = value
    for label, state in (("first", first), ("second", second)):
        for key in ("token_embedding", "position_embedding", "lm_head"):
            payload[f"full_adam_{label}_{key}"] = state[key]
        for i, block in enumerate(state["blocks"]):
            for name, value in block.items():
                payload[f"full_adam_{label}_block_{i}_{name}"] = value
    payload["full_adam_step"] = np.asarray(total_steps)
    atomic_savez(destination, **payload)


def train_transformer(text, output_path, steps=100, batch_size=1,
                      sequence_length=32, learning_rate=0.0003, seed=42,
                      resume=False, grad_clip=1.0, checkpoint_every=100,
                      progress_callback=None, config=None):
    if min(steps, batch_size, sequence_length) <= 0 or learning_rate <= 0:
        raise ValueError("steps, batch_size, sequence_length, and learning_rate must be positive")
    if grad_clip < 0:
        raise ValueError("grad_clip cannot be negative")
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every cannot be negative")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        if not destination.is_file():
            raise FileNotFoundError(f"Cannot resume: checkpoint not found: {destination}")
        model = TinyTransformer.load(destination)
        if sequence_length > model.config.max_seq_len:
            raise ValueError("sequence_length exceeds checkpoint max_seq_len")
        if config is not None:
            fields = ("vocab_size", "d_model", "n_heads", "n_layers",
                      "d_ff", "max_seq_len", "norm_eps")
            if any(getattr(config, key) != getattr(model.config, key) for key in fields):
                raise ValueError("requested architecture does not match the resumed checkpoint")
    else:
        config = config or ModelConfig(max_seq_len=max(128, sequence_length), seed=seed)
        config.validate()
        if sequence_length > config.max_seq_len:
            raise ValueError("sequence_length exceeds configured max_seq_len")
        model = TinyTransformer(config)
    dataset = TokenDataset(text, sequence_length=sequence_length)
    rng = np.random.default_rng(seed)
    params = model.parameters()
    if resume:
        first, second, step_offset = _adam_state_from_checkpoint(destination, params)
    else:
        first, second, step_offset = _state_like(params), _state_like(params), 0
    losses = []
    completed_steps = 0
    try:
        for local_step in range(1, steps + 1):
            inputs, targets = dataset.sample_train(batch_size, rng)
            grads = _state_like(params)
            batch_loss = 0.0
            for row, target in zip(inputs, targets):
                logits, cache = model.forward_with_cache(row)
                loss, grad_logits = cross_entropy_with_grad(logits, target)
                batch_loss += loss
                _accumulate(grads, model.backward(grad_logits, cache))
            for array in _all_arrays(grads):
                array /= batch_size
            _clip(grads, grad_clip)
            _adam(params, grads, first, second, step_offset + local_step, learning_rate)
            step_loss = batch_loss / batch_size
            losses.append(step_loss)
            completed_steps = local_step
            if checkpoint_every and local_step % checkpoint_every == 0:
                _save_training_checkpoint(
                    model, destination, first, second, step_offset + local_step
                )
            if progress_callback is not None:
                progress_callback({
                    "step": local_step,
                    "total_steps": step_offset + local_step,
                    "loss": float(step_loss),
                })
    except KeyboardInterrupt:
        _save_training_checkpoint(
            model, destination, first, second, step_offset + completed_steps
        )
        print("\nTraining interrupted. Resumable checkpoint saved at {}.".format(destination))
        raise
    validation_loss = _evaluate(model, dataset, batch_size=min(batch_size, 4))
    _save_training_checkpoint(model, destination, first, second, step_offset + steps)
    return model, {"steps": steps, "total_steps": step_offset + steps,
                   "training_loss": float(np.mean(losses)),
                   "validation_loss": validation_loss}


def _evaluate_head(model, dataset, batch_size, rng):
    losses = []
    for x, y in dataset.iter_validation(batch_size=min(batch_size, 4), max_batches=32):
        features = np.concatenate([model.forward_features(row) for row in x], axis=0)
        targets = y.reshape(-1)
        logits = features @ model.lm_head
        shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(shifted).sum(axis=1))
        losses.append(float(np.mean(log_z - shifted[np.arange(len(targets)), targets])))
    return float(np.mean(losses))


def train_transformer_head(text, output_path, steps=100, batch_size=2,
                           sequence_length=32, learning_rate=0.001, seed=42,
                           resume=False):
    """Train the vocabulary projection while keeping the Transformer backbone frozen."""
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
