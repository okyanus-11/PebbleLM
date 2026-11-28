import numpy as np
import pytest

from pebble.neural import NeuralBigram, train_neural_bigram


CORPUS = "PebbleLM is a tiny local model. PebbleLM learns from bytes. "


def test_neural_bigram_shapes_and_checkpoint(tmp_path):
    model = NeuralBigram(embedding_dim=8, seed=3)
    assert model.logits([256, 65]).shape == (2, 259)
    path = tmp_path / "neural.npz"
    model.save(path)
    loaded = NeuralBigram.load(path)
    np.testing.assert_allclose(model.logits([65]), loaded.logits([65]))


def test_neural_bigram_training_writes_checkpoint(tmp_path):
    path = tmp_path / "nested" / "model.npz"
    model, metrics = train_neural_bigram(CORPUS, path, steps=12, batch_size=8, embedding_dim=8, seed=1)
    assert path.is_file()
    assert metrics["steps"] == 12
    assert metrics["total_steps"] == 12
    assert np.isfinite(metrics["train_loss"])
    assert np.isfinite(metrics["validation_loss"])
    model2 = NeuralBigram.load(path)
    assert model2.logits([256]).shape == (1, 259)


def test_training_can_resume_adam_state(tmp_path):
    path = tmp_path / "resume.npz"
    _, first = train_neural_bigram(CORPUS, path, steps=5, batch_size=8, embedding_dim=8, seed=7)
    _, second = train_neural_bigram(CORPUS, path, steps=4, batch_size=8, embedding_dim=8, seed=7, resume=True)
    assert first["total_steps"] == 5
    assert second["steps"] == 4
    assert second["total_steps"] == 9
    with np.load(path, allow_pickle=False) as checkpoint:
        assert int(checkpoint["optimizer_step"].item()) == 9
        assert "adam_first_0" in checkpoint.files
        assert "adam_second_2" in checkpoint.files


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


def test_resume_requires_existing_optimizer_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        train_neural_bigram(CORPUS, tmp_path / "missing.npz", steps=2, resume=True)
