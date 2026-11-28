import math
from types import SimpleNamespace

import numpy as np

from pebble.evaluation import evaluate_model


class UniformModel:
    config = SimpleNamespace(max_seq_len=3, vocab_size=259)

    def forward(self, token_ids):
        return np.zeros((len(token_ids), self.config.vocab_size), dtype=np.float32)


def test_evaluation_counts_every_next_token_once_and_reports_metrics():
    metrics = evaluate_model(UniformModel(), "abcde", sequence_length=3)
    assert metrics["tokens"] == 6
    assert math.isclose(metrics["loss"], math.log(259), rel_tol=1e-7)
    assert math.isclose(metrics["perplexity"], 259, rel_tol=1e-7)
    assert math.isclose(metrics["bits_per_token"], math.log2(259), rel_tol=1e-7)


def test_evaluation_rejects_context_longer_than_model_limit():
    import pytest

    with pytest.raises(ValueError, match="context limit"):
        evaluate_model(UniformModel(), "some text", sequence_length=4)
