import numpy as np
import pytest

from pebble.config import ModelConfig
from pebble.generation import generate
from pebble.model import TinyTransformer
from pebble.tokenizer import BOS, EOS, PAD


class FixedModel:
    def __init__(self, token):
        self.config = ModelConfig(max_seq_len=8)
        self.token = token

    def forward(self, ids):
        logits = np.full((len(ids), self.config.vocab_size), -20.0)
        logits[-1, self.token] = 20.0
        return logits


def test_greedy_generation_stops_at_eos():
    result = generate(FixedModel(EOS), [BOS], max_new_tokens=5, temperature=0)
    assert result == [BOS, EOS]


def test_generation_never_emits_bos_or_pad():
    result = generate(FixedModel(BOS), [BOS], max_new_tokens=1, temperature=0)
    assert result[-1] not in (BOS, PAD)


@pytest.mark.parametrize("kwargs", [
    {"top_p": 0}, {"top_p": 1.1}, {"repetition_penalty": 0},
    {"temperature": -1}, {"max_new_tokens": -1},
])
def test_invalid_sampling_settings_raise(kwargs):
    model = TinyTransformer(ModelConfig(d_model=8, n_heads=2, n_layers=1,
                                        d_ff=12, max_seq_len=8))
    with pytest.raises(ValueError):
        generate(model, [BOS], **kwargs)
