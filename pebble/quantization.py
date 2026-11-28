"""Symmetric INT8 weight-only quantization for CPU Transformer inference."""
import json
from pathlib import Path
import numpy as np
from .config import ModelConfig
from .gradients import rms_norm_forward, gelu_tanh_forward
from .model import TinyTransformer, _softmax


def _quantize_columns(weight):
    weight = np.asarray(weight, dtype=np.float32)
    scales = np.max(np.abs(weight), axis=0) / 127.0
    scales = np.where(scales > 0, scales, 1.0).astype(np.float32)
    return np.clip(np.rint(weight / scales), -127, 127).astype(np.int8), scales


def quantize_checkpoint(source, destination):
    """Convert a float32 Transformer checkpoint into an INT8 weight-only file."""
    model = TinyTransformer.load(source)
    payload = {"model_type": np.asarray("quantized_transformer"),
               "config_json": np.asarray(json.dumps(model.config.__dict__))}
    weights = [("token_embedding", model.token_embedding),
               ("position_embedding", model.position_embedding),
               ("lm_head", model.lm_head)]
    for i, block in enumerate(model.blocks):
        for name in ("wq", "wk", "wv", "wo", "w1", "w2"):
            weights.append((f"block_{i}_{name}", block[name]))
        for name in ("b1", "b2"):
            payload[f"block_{i}_{name}"] = block[name]
    original = stored = 0
    for name, weight in weights:
        q, scale = _quantize_columns(weight)
        payload[name + "_int8"] = q
        payload[name + "_scale"] = scale
        original += weight.nbytes
        stored += q.nbytes + scale.nbytes
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **payload)
    return {"float32_weight_bytes": original, "quantized_weight_bytes": stored,
            "storage_ratio": original / stored}


class QuantizedTransformer:
    """Inference-only model with INT8 persistent weights and float32 activations."""
    def __init__(self, config, arrays):
        self.config, self._arrays = config, arrays

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["model_type"].item()) != "quantized_transformer":
                raise ValueError("Not a quantized Transformer checkpoint")
            config = ModelConfig(**json.loads(str(data["config_json"].item())))
            config.validate()
            arrays = {k: data[k].copy() for k in data.files
                      if k not in ("model_type", "config_json")}
        return cls(config, arrays)

    def _w(self, name):
        return self._arrays[name + "_int8"].astype(np.float32) * self._arrays[name + "_scale"]

    def forward(self, token_ids):
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or not ids.size:
            raise ValueError("token_ids must be a non-empty 1D sequence")
        ids = ids[-self.config.max_seq_len:]
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("Token ID outside vocabulary")
        length, heads = ids.size, self.config.n_heads
        dim, hd = self.config.d_model, self.config.d_model // heads
        x = self._w("token_embedding")[ids] + self._w("position_embedding")[:length]
        mask = np.triu(np.full((length, length), -1e9, np.float32), k=1)[None, :, :]
        for i in range(self.config.n_layers):
            p = f"block_{i}_"
            residual = x
            norm, _ = rms_norm_forward(x, self.config.norm_eps)
            q = (norm @ self._w(p+"wq")).reshape(length, heads, hd).transpose(1,0,2)
            k = (norm @ self._w(p+"wk")).reshape(length, heads, hd).transpose(1,0,2)
            v = (norm @ self._w(p+"wv")).reshape(length, heads, hd).transpose(1,0,2)
            scores = (q @ k.transpose(0,2,1)) / np.sqrt(hd) + mask
            context = _softmax(scores) @ v
            context = context.transpose(1,0,2).reshape(length, dim)
            x = residual + context @ self._w(p+"wo")
            residual = x
            norm, _ = rms_norm_forward(x, self.config.norm_eps)
            hidden, _ = gelu_tanh_forward(norm @ self._w(p+"w1") + self._arrays[p+"b1"])
            x = residual + hidden @ self._w(p+"w2") + self._arrays[p+"b2"]
        features, _ = rms_norm_forward(x, self.config.norm_eps)
        return features @ self._w("lm_head")
