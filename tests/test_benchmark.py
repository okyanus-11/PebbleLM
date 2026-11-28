import numpy as np
import pytest

from pebble.benchmark import benchmark_generation
from pebble.config import ModelConfig
from pebble.tokenizer import BOS, EOS


class EosModel:
    config = ModelConfig(max_seq_len=8)

    def forward(self, ids):
        logits = np.full((len(ids), self.config.vocab_size), -100.0)
        logits[-1, EOS] = 100.0
        return logits


def test_benchmark_reports_generation_and_memory_metrics():
    result = benchmark_generation(EosModel(), [BOS], max_new_tokens=4,
                                  warmup_tokens=1)
    assert result["generated_tokens"] == 1
    assert result["elapsed_seconds"] >= 0
    assert result["tokens_per_second"] >= 0
    assert result["peak_rss_bytes"] > 0
    assert "rss_after_bytes" in result


@pytest.mark.parametrize("kwargs", [
    {"max_new_tokens": 0}, {"warmup_tokens": -1},
])
def test_benchmark_rejects_invalid_lengths(kwargs):
    with pytest.raises(ValueError):
        benchmark_generation(EosModel(), [BOS], **kwargs)
