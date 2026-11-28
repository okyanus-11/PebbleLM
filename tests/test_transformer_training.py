import numpy as np
import pytest

from pebble.config import ModelConfig
from pebble.model import TinyTransformer
from pebble.transformer_training import train_transformer_head


def test_forward_features_match_forward_projection():
    model = TinyTransformer(ModelConfig(d_model=8, n_heads=2, n_layers=1, d_ff=16, max_seq_len=8))
    features = model.forward_features([1, 2, 3])
    np.testing.assert_allclose(model.forward([1, 2, 3]), features @ model.lm_head)


def test_transformer_head_training_updates_checkpoint(tmp_path):
    path = tmp_path / "transformer.npz"
    text = ("PebbleLM learns from small local text. " * 80)
    model, metrics = train_transformer_head(
        text, path, steps=3, batch_size=1, sequence_length=8, seed=7
    )
    assert path.exists()
    assert metrics["total_steps"] == 3
    assert np.isfinite(metrics["training_loss"])
    assert np.isfinite(metrics["validation_loss"])
    assert model.forward([1, 2]).shape == (2, 259)
    with np.load(path, allow_pickle=False) as data:
        assert int(data["head_adam_step"]) == 3


def test_transformer_head_resume(tmp_path):
    path = tmp_path / "transformer.npz"
    text = ("Local models learn token patterns. " * 80)
    train_transformer_head(text, path, steps=2, batch_size=1, sequence_length=8)
    _, metrics = train_transformer_head(
        text, path, steps=2, batch_size=1, sequence_length=8, resume=True
    )
    assert metrics["total_steps"] == 4


def test_resume_missing_checkpoint_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        train_transformer_head("enough text " * 50, tmp_path / "missing.npz", resume=True)
