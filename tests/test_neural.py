import numpy as np
import pytest

from pebble.neural import NeuralBigram, train_neural_bigram


def test_neural_bigram_shapes_and_checkpoint(tmp_path):
    model = NeuralBigram(embedding_dim=8, seed=3)
    assert model.logits([256, 65]).shape == (2, 259)
    path = tmp_path / "neural.npz"
    model.save(path)
    loaded = NeuralBigram.load(path)
    np.testing.assert_allclose(model.logits([65]), loaded.logits([65]))


def test_neural_bigram_training_writes_checkpoint(tmp_path):
    path = tmp_path / "nested" / "model.npz"
    model, metrics = train_neural_bigram(
        "PebbleLM is a tiny local model. PebbleLM learns from bytes. ",
        path,
        steps=12,
        batch_size=8,
        embedding_dim=8,
        seed=1,
    )
    assert path.is_file()
    assert metrics["steps"] == 12
    assert np.isfinite(metrics["train_loss"])
    assert np.isfinite(metrics["validation_loss"])
    assert model.logits([256]).shape == (1, 259)


@pytest.mark.parametrize("kwargs", [
    {"steps": 0},
    {"batch_size": 0},
    {"learning_rate": 0},
])
def test_neural_bigram_rejects_invalid_training_settings(tmp_path, kwargs):
    options = {"steps": 2, "batch_size": 2, "learning_rate": 0.01}
    options.update(kwargs)
    with pytest.raises(ValueError):
        train_neural_bigram("some corpus text", tmp_path / "model.npz", **options)
