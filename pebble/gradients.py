"""Small NumPy gradient primitives used by PebbleLM's Transformer trainer.

These functions are deliberately standalone so their derivatives can be
checked independently before they are wired into the full model.
"""
import numpy as np


def cross_entropy_with_grad(logits, targets):
    """Mean next-token cross entropy and its gradient with respect to logits."""
    scores = np.asarray(logits, dtype=np.float32)
    labels = np.asarray(targets, dtype=np.int64)
    if scores.ndim != 2 or labels.shape != (scores.shape[0],):
        raise ValueError("logits must be (batch, vocab) and targets must be (batch,)")
    if not len(labels):
        raise ValueError("batch must not be empty")
    if np.any(labels < 0) or np.any(labels >= scores.shape[1]):
        raise ValueError("target ID outside vocabulary")
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    loss = -np.mean(np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-30)))
    grad = probs
    grad[np.arange(len(labels)), labels] -= 1.0
    grad /= len(labels)
    return float(loss), grad


def rms_norm_forward(x, eps=1e-5):
    """RMS normalization without learned scale; returns output and inverse RMS."""
    values = np.asarray(x, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + eps)
    return values * inv_rms, inv_rms


def rms_norm_backward(grad_out, x, inv_rms):
    """Backpropagate through rms_norm_forward."""
    grad = np.asarray(grad_out, dtype=np.float32)
    values = np.asarray(x, dtype=np.float32)
    width = values.shape[-1]
    projection = np.mean(grad * values, axis=-1, keepdims=True)
    return inv_rms * (grad - values * (inv_rms * inv_rms) * projection)


def softmax_backward(grad_out, probabilities):
    """Vector-Jacobian product for softmax along the final axis."""
    grad = np.asarray(grad_out, dtype=np.float32)
    probs = np.asarray(probabilities, dtype=np.float32)
    if grad.shape != probs.shape:
        raise ValueError("grad_out and probabilities must have matching shapes")
    return probs * (grad - np.sum(grad * probs, axis=-1, keepdims=True))


def gelu_tanh_forward(x):
    """GELU using the tanh approximation used by TinyTransformer."""
    values = np.asarray(x, dtype=np.float32)
    c = np.sqrt(2.0 / np.pi)
    inner = c * (values + 0.044715 * values**3)
    tanh_inner = np.tanh(inner)
    output = 0.5 * values * (1.0 + tanh_inner)
    return output, tanh_inner


def gelu_tanh_backward(grad_out, x, tanh_inner):
    """Backpropagate through gelu_tanh_forward."""
    values = np.asarray(x, dtype=np.float32)
    grad = np.asarray(grad_out, dtype=np.float32)
    c = np.sqrt(2.0 / np.pi)
    inner_derivative = c * (1.0 + 3.0 * 0.044715 * values**2)
    derivative = 0.5 * (1.0 + tanh_inner) + (
        0.5 * values * (1.0 - tanh_inner**2) * inner_derivative
    )
    return grad * derivative
