import numpy as np
import pytest

from pebble.bigram import BigramLanguageModel


def test_training_learns_observed_transitions():
    model = BigramLanguageModel()
    pairs = model.train_text("abab")
    assert pairs == 5
    probs = model.probabilities(ord("a"))
    assert probs[ord("b")] == 1.0
    assert probs[ord("z")] == 0.0
    assert np.isclose(probs.sum(), 1.0)


def test_unseen_context_backs_off_to_corpus_distribution():
    model = BigramLanguageModel()
    model.train_text("abab")
    probs = model.probabilities(ord("z"))
    assert probs[ord("a")] > 0
    assert probs[ord("z")] == 0
    assert np.isclose(probs.sum(), 1.0)


def test_generate_is_deterministic_with_seed():
    model = BigramLanguageModel()
    model.train_text("hello world " * 20)
    assert model.generate([256, ord("h")], 20, seed=7) == model.generate(
        [256, ord("h")], 20, seed=7
    )


def test_checkpoint_round_trip(tmp_path):
    model = BigramLanguageModel()
    model.train_text("small local model")
    path = tmp_path / "bigram.npz"
    model.save(path)
    loaded = BigramLanguageModel.load(path)
    np.testing.assert_array_equal(model.counts, loaded.counts)
    assert loaded.perplexity("small") > 0


def test_rejects_negative_smoothing():
    with pytest.raises(ValueError):
        BigramLanguageModel(smoothing=-0.1)
