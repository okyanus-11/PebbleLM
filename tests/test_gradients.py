import numpy as np
import pytest

from pebble.gradients import (
    cross_entropy_with_grad,
    gelu_tanh_backward,
    gelu_tanh_forward,
    rms_norm_backward,
    rms_norm_forward,
    softmax_backward,
)


def finite_difference(function, values, epsilon=1e-3):
    result = np.zeros_like(values, dtype=np.float32)
    for index in np.ndindex(values.shape):
        plus = values.copy()
        minus = values.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        result[index] = (function(plus) - function(minus)) / (2 * epsilon)
    return result


def test_cross_entropy_gradient_matches_finite_difference():
    logits = np.array([[0.2, -0.4, 0.7], [1.0, 0.1, -0.2]], dtype=np.float32)
    targets = np.array([2, 0])
    loss, grad = cross_entropy_with_grad(logits, targets)
    numeric = finite_difference(lambda x: cross_entropy_with_grad(x, targets)[0], logits)
    assert np.isfinite(loss)
    np.testing.assert_allclose(grad, numeric, atol=2e-4, rtol=2e-3)


def test_rms_norm_gradient_matches_finite_difference():
    x = np.array([[0.2, -0.7, 1.1], [0.4, 0.8, -0.3]], dtype=np.float32)
    upstream = np.array([[0.3, -0.2, 0.5], [-0.1, 0.6, 0.2]], dtype=np.float32)
    _, inv = rms_norm_forward(x)
    analytic = rms_norm_backward(upstream, x, inv)
    numeric = finite_difference(lambda z: float(np.sum(rms_norm_forward(z)[0] * upstream)), x)
    np.testing.assert_allclose(analytic, numeric, atol=3e-4, rtol=3e-3)


def test_softmax_gradient_matches_finite_difference():
    x = np.array([[0.2, -0.7, 1.1]], dtype=np.float32)
    upstream = np.array([[0.3, -0.2, 0.5]], dtype=np.float32)
    shifted = x - x.max(axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=-1, keepdims=True)
    analytic = softmax_backward(upstream, probs)
    numeric = finite_difference(
        lambda z: float(np.sum(
            (lambda s: np.exp(s) / np.exp(s).sum(axis=-1, keepdims=True))(
                z - z.max(axis=-1, keepdims=True)
            ) * upstream
        )), x
    )
    np.testing.assert_allclose(analytic, numeric, atol=2e-4, rtol=2e-3)


def test_gelu_gradient_matches_finite_difference():
    x = np.array([[-0.8, -0.1, 0.4, 1.2]], dtype=np.float32)
    upstream = np.array([[0.2, -0.3, 0.7, 0.1]], dtype=np.float32)
    _, tanh_inner = gelu_tanh_forward(x)
    analytic = gelu_tanh_backward(upstream, x, tanh_inner)
    numeric = finite_difference(
        lambda z: float(np.sum(gelu_tanh_forward(z)[0] * upstream)), x
    )
    np.testing.assert_allclose(analytic, numeric, atol=3e-4, rtol=3e-3)


def test_shape_errors_are_clear():
    with pytest.raises(ValueError):
        cross_entropy_with_grad(np.zeros((2, 3)), np.zeros(3, dtype=np.int64))
    with pytest.raises(ValueError):
        softmax_backward(np.zeros((2, 3)), np.zeros((3, 2)))
