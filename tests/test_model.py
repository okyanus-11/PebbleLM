import numpy as np
from pebble.config import ModelConfig
from pebble.model import TinyTransformer

def test_forward_shape_and_finiteness():
    cfg = ModelConfig(d_model=16, n_heads=4, n_layers=1, d_ff=32, max_seq_len=16)
    model = TinyTransformer(cfg)
    logits = model.forward([1, 2, 3])
    assert logits.shape == (3, 259)
    assert np.isfinite(logits).all()

def test_checkpoint_round_trip(tmp_path):
    cfg = ModelConfig(d_model=16, n_heads=4, n_layers=1, d_ff=32, max_seq_len=16)
    model = TinyTransformer(cfg)
    path = tmp_path / "tiny.npz"
    model.save(str(path))
    loaded = TinyTransformer.load(str(path))
    np.testing.assert_allclose(model.forward([1, 2]), loaded.forward([1, 2]))
