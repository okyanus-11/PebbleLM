import numpy as np
import pytest

from pebble.dataset import TokenDataset
from pebble.tokenizer import BOS, EOS


def test_batches_are_shifted_next_token_windows():
    dataset = TokenDataset("abcdefghijklmnopqrstuvwxyz" * 10, sequence_length=8)
    x, y = dataset.sample_train(4, np.random.default_rng(3))
    assert x.shape == y.shape == (4, 8)
    np.testing.assert_array_equal(x[:, 1:], y[:, :-1])


def test_dataset_contains_boundary_tokens():
    dataset = TokenDataset("hello world " * 20, sequence_length=5)
    assert dataset.train_tokens[0] == BOS
    assert dataset.validation_tokens[-1] == EOS


def test_short_corpus_still_gets_a_full_validation_window():
    dataset = TokenDataset(
        "PebbleLM is a tiny local language model smoke test. " * 2,
        sequence_length=32,
    )
    x, y = dataset.sample_validation(2, np.random.default_rng(4))
    assert x.shape == y.shape == (2, 32)


def test_corpus_too_short_for_two_windows_is_rejected():
    with pytest.raises(ValueError, match="separate training and validation"):
        TokenDataset("tiny", sequence_length=8)


def test_sampling_is_reproducible():
    dataset = TokenDataset("repeat this corpus " * 20, sequence_length=6)
    a = dataset.sample_train(3, np.random.default_rng(9))
    b = dataset.sample_train(3, np.random.default_rng(9))
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_validation_iterator_is_deterministic_and_shifted():
    dataset = TokenDataset("validation windows are useful " * 30, sequence_length=8)
    batches = list(dataset.iter_validation(batch_size=2, max_batches=3))
    assert batches
    assert len(batches) <= 3
    for x, y in batches:
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])


def test_validation_iterator_respects_cap_and_rejects_invalid_limits():
    dataset = TokenDataset("validation windows are useful " * 30, sequence_length=8)
    assert len(list(dataset.iter_validation(batch_size=1, max_batches=2))) <= 2
    with pytest.raises(ValueError):
        list(dataset.iter_validation(batch_size=0))
    with pytest.raises(ValueError):
        list(dataset.iter_validation(max_batches=0))


@pytest.mark.parametrize("kwargs", [
    {"sequence_length": 0},
    {"validation_fraction": 0},
    {"validation_fraction": 1},
])
def test_invalid_dataset_settings(kwargs):
    with pytest.raises(ValueError):
        TokenDataset("some sufficiently long training text " * 5, **kwargs)


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        TokenDataset("   ")
