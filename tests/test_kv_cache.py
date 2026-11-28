import numpy as np

from pebble.config import ModelConfig
from pebble.model import TinyTransformer
from pebble.quantization import QuantizedTransformer, quantize_checkpoint


def small_model():
    return TinyTransformer(ModelConfig(
        d_model=8, n_heads=2, n_layers=2, d_ff=12, max_seq_len=12, seed=17
    ))


def assert_incremental_matches_full(model, tokens):
    cache = None
    for position, token in enumerate(tokens):
        incremental, cache = model.forward_step(token, position, cache)
        full = model.forward(tokens[:position + 1])[-1]
        np.testing.assert_allclose(incremental, full, rtol=2e-5, atol=2e-5)


def test_float32_incremental_cache_matches_full_prefix(tmp_path):
    model = small_model()
    assert_incremental_matches_full(model, [1, 22, 3, 44, 5])


def test_quantized_incremental_cache_matches_full_prefix(tmp_path):
    source = tmp_path / "float.npz"
    target = tmp_path / "int8.npz"
    small_model().save(source)
    quantize_checkpoint(source, target)
    model = QuantizedTransformer.load(target)
    assert_incremental_matches_full(model, [1, 22, 3, 44, 5])
