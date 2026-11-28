import numpy as np
import pytest
from pebble.config import ModelConfig
from pebble.model import TinyTransformer
from pebble.gradients import cross_entropy_with_grad
from pebble.transformer_training import train_transformer


def tiny_model():
    return TinyTransformer(ModelConfig(d_model=4, n_heads=2, n_layers=1,
                                       d_ff=6, max_seq_len=8, seed=3))


def test_full_backward_produces_finite_gradients_for_all_parameters():
    model = tiny_model()
    logits, cache = model.forward_with_cache([1, 2, 3])
    _, dlogits = cross_entropy_with_grad(logits, np.array([2, 3, 4]))
    grads = model.backward(dlogits, cache)
    for key in ("token_embedding", "position_embedding", "lm_head"):
        assert np.isfinite(grads[key]).all()
    for block in grads["blocks"]:
        for value in block.values():
            assert np.isfinite(value).all()


def test_attention_gradient_matches_finite_difference():
    model = tiny_model()
    tokens = np.array([1, 2, 3])
    targets = np.array([2, 3, 4])
    logits, cache = model.forward_with_cache(tokens)
    _, dlogits = cross_entropy_with_grad(logits, targets)
    grads = model.backward(dlogits, cache)
    original = float(model.blocks[0]["wq"][0, 0])
    eps = 1e-3
    model.blocks[0]["wq"][0, 0] = original + eps
    plus = cross_entropy_with_grad(model.forward(tokens), targets)[0]
    model.blocks[0]["wq"][0, 0] = original - eps
    minus = cross_entropy_with_grad(model.forward(tokens), targets)[0]
    model.blocks[0]["wq"][0, 0] = original
    numeric = (plus - minus) / (2 * eps)
    np.testing.assert_allclose(grads["blocks"][0]["wq"][0, 0], numeric,
                               atol=2e-3, rtol=2e-2)


def test_full_training_updates_checkpoint_and_resumes(tmp_path):
    path = tmp_path / "full.npz"
    corpus = "PebbleLM learns local language patterns. " * 30
    model, metrics = train_transformer(corpus, path, steps=2, batch_size=1,
                                        sequence_length=8, seed=11)
    assert path.exists()
    assert metrics["total_steps"] == 2
    assert np.isfinite(metrics["training_loss"])
    assert np.isfinite(metrics["validation_loss"])
    with np.load(path, allow_pickle=False) as data:
        assert int(data["full_adam_step"]) == 2
        assert "full_adam_first_block_0_wq" in data.files
    _, resumed = train_transformer(corpus, path, steps=1, batch_size=1,
                                   sequence_length=8, resume=True)
    assert resumed["total_steps"] == 3


def test_head_only_checkpoint_cannot_resume_full_training(tmp_path):
    path = tmp_path / "head.npz"
    tiny_model().save(path)
    with pytest.raises(ValueError, match="optimizer state"):
        train_transformer("enough corpus text. " * 30, path, steps=1,
                          sequence_length=8, resume=True)
