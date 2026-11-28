"""Small, readable decoder-only Transformer reference implementation."""
import json
import numpy as np
from .config import ModelConfig

def _norm(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

def _softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)

class TinyTransformer:
    def __init__(self, config):
        config.validate()
        self.config = config
        rng = np.random.default_rng(config.seed)
        d, f, v = config.d_model, config.d_ff, config.vocab_size
        self.token_embedding = self._weight(rng, v, d)
        self.position_embedding = self._weight(rng, config.max_seq_len, d)
        self.blocks = []
        for _ in range(config.n_layers):
            block = {k: self._weight(rng, d, d) for k in ("wq", "wk", "wv", "wo")}
            block.update({"w1": self._weight(rng, d, f), "w2": self._weight(rng, f, d),
                          "b1": np.zeros(f, np.float32), "b2": np.zeros(d, np.float32)})
            self.blocks.append(block)
        self.lm_head = self._weight(rng, d, v)

    @staticmethod
    def _weight(rng, rows, cols):
        return rng.normal(0, 1 / np.sqrt(rows), (rows, cols)).astype(np.float32)

    def parameter_count(self):
        arrays = [self.token_embedding, self.position_embedding, self.lm_head]
        for block in self.blocks: arrays.extend(block.values())
        return sum(a.size for a in arrays)

    def forward_features(self, token_ids):
        """Return final normalized hidden states before the vocabulary projection."""
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or not ids.size:
            raise ValueError("token_ids must be a non-empty 1D sequence")
        ids = ids[-self.config.max_seq_len:]
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("Token ID outside vocabulary")
        length, heads = ids.size, self.config.n_heads
        head_dim = self.config.d_model // heads
        x = self.token_embedding[ids] + self.position_embedding[:length]
        mask = np.triu(np.full((length, length), -1e9, np.float32), k=1)
        for b in self.blocks:
            residual = x
            h = _norm(x, self.config.norm_eps)
            q = (h @ b["wq"]).reshape(length, heads, head_dim).transpose(1, 0, 2)
            k = (h @ b["wk"]).reshape(length, heads, head_dim).transpose(1, 0, 2)
            v = (h @ b["wv"]).reshape(length, heads, head_dim).transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(head_dim) + mask[None]
            attn = _softmax(scores)
            h = (attn @ v).transpose(1, 0, 2).reshape(length, self.config.d_model)
            x = residual + h @ b["wo"]
            residual = x
            h = _norm(x, self.config.norm_eps) @ b["w1"] + b["b1"]
            h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * h**3)))
            x = residual + h @ b["w2"] + b["b2"]
        return _norm(x, self.config.norm_eps)

    def forward(self, token_ids):
        return self.forward_features(token_ids) @ self.lm_head

    def save(self, path):
        payload = {"token_embedding": self.token_embedding, "position_embedding": self.position_embedding,
                   "lm_head": self.lm_head, "config_json": np.asarray(json.dumps(self.config.__dict__))}
        for i, block in enumerate(self.blocks):
            for name, value in block.items(): payload[f"block_{i}_{name}"] = value
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            config = ModelConfig(**json.loads(str(data["config_json"].item())))
            model = cls(config)
            model.token_embedding = data["token_embedding"].copy()
            model.position_embedding = data["position_embedding"].copy()
            model.lm_head = data["lm_head"].copy()
            for i, block in enumerate(model.blocks):
                for name in block: block[name] = data[f"block_{i}_{name}"].copy()
        return model
