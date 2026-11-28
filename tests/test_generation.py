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


def test_utf8_constrained_generation_emits_valid_utf8():
    class ByteSequenceModel:
        def __init__(self):
            self.config = ModelConfig(max_seq_len=8)
            self.calls = 0

        def forward(self, ids):
            logits = np.full((len(ids), self.config.vocab_size), -100.0)
            choices = [0xE2, 0x82, 0xAC, EOS]
            choice = choices[min(self.calls, len(choices) - 1)]
            logits[-1, choice] = 100.0
            if self.calls == 1:
                # The model strongly prefers ASCII 'A', but it is not a
                # legal continuation byte after the initial 0xE2.
                logits[-1, 0x41] = 110.0
            self.calls += 1
            return logits

    result = generate(ByteSequenceModel(), [BOS], max_new_tokens=5,
                      temperature=0, valid_utf8=True)
    from pebble.tokenizer import ByteTokenizer
    decoded = ByteTokenizer().decode(result[1:])
    assert decoded == "€"


def test_utf8_constraint_can_be_disabled_for_raw_byte_experiments():
    class InvalidByteModel:
        config = ModelConfig(max_seq_len=8)

        def forward(self, ids):
            logits = np.full((len(ids), self.config.vocab_size), -100.0)
            logits[-1, 0xFF] = 100.0
            return logits

    result = generate(InvalidByteModel(), [BOS], max_new_tokens=1,
                      temperature=0, valid_utf8=False)
    assert result[-1] == 0xFF
