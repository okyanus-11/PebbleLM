"""Small decoder-only Transformer with NumPy reverse-mode differentiation."""
import json
import numpy as np
from .config import ModelConfig
from .storage import atomic_savez
from .gradients import rms_norm_forward, rms_norm_backward, softmax_backward, gelu_tanh_forward, gelu_tanh_backward


def _norm(x, eps):
    return rms_norm_forward(x, eps)[0]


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
        for block in self.blocks:
            arrays.extend(block.values())
        return sum(a.size for a in arrays)

    def forward_with_cache(self, token_ids):
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or not ids.size:
            raise ValueError("token_ids must be a non-empty 1D sequence")
        ids = ids[-self.config.max_seq_len:]
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("Token ID outside vocabulary")
        length, heads = ids.size, self.config.n_heads
        dim, head_dim = self.config.d_model, self.config.d_model // heads
        x = self.token_embedding[ids] + self.position_embedding[:length]
        mask = np.triu(np.full((length, length), -1e9, np.float32), k=1)[None, :, :]
        caches = []
        for block in self.blocks:
            residual1 = x
            norm1, inv1 = rms_norm_forward(x, self.config.norm_eps)
            q = (norm1 @ block["wq"]).reshape(length, heads, head_dim).transpose(1, 0, 2)
            k = (norm1 @ block["wk"]).reshape(length, heads, head_dim).transpose(1, 0, 2)
            v = (norm1 @ block["wv"]).reshape(length, heads, head_dim).transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) / np.sqrt(head_dim) + mask
            attn = _softmax(scores)
            context = attn @ v
            context_flat = context.transpose(1, 0, 2).reshape(length, dim)
            attn_out = context_flat @ block["wo"]
            residual2 = residual1 + attn_out
            norm2, inv2 = rms_norm_forward(residual2, self.config.norm_eps)
            pre_gelu = norm2 @ block["w1"] + block["b1"]
            gelu, tanh_inner = gelu_tanh_forward(pre_gelu)
            x = residual2 + gelu @ block["w2"] + block["b2"]
            caches.append((residual1, norm1, inv1, q, k, v, attn, context,
                           context_flat, residual2, norm2, inv2, pre_gelu,
                           tanh_inner, gelu))
        features, final_inv = rms_norm_forward(x, self.config.norm_eps)
        return features @ self.lm_head, (ids, caches, x, features, final_inv)

    def forward_step(self, token_id, position, cache=None):
        """Process one token using preallocated per-layer key/value caches."""
        token_id, position = int(token_id), int(position)
        if token_id < 0 or token_id >= self.config.vocab_size:
            raise ValueError("Token ID outside vocabulary")
        if position < 0 or position >= self.config.max_seq_len:
            raise ValueError("position exceeds model context limit")
        heads, dim = self.config.n_heads, self.config.d_model
        head_dim = dim // heads
        if cache is None:
            cache = {
                "length": 0,
                "layers": [
                    {
                        "k": np.empty((heads, self.config.max_seq_len, head_dim), dtype=np.float32),
                        "v": np.empty((heads, self.config.max_seq_len, head_dim), dtype=np.float32),
                    }
                    for _ in self.blocks
                ],
            }
        if position != cache["length"]:
            raise ValueError("position must match the current KV cache length")

        x = self.token_embedding[token_id:token_id + 1] + self.position_embedding[position:position + 1]
        for index, block in enumerate(self.blocks):
            residual1 = x
            norm1 = _norm(x, self.config.norm_eps)
            q = (norm1 @ block["wq"]).reshape(1, heads, head_dim).transpose(1, 0, 2)
            k = (norm1 @ block["wk"]).reshape(1, heads, head_dim).transpose(1, 0, 2)
            v = (norm1 @ block["wv"]).reshape(1, heads, head_dim).transpose(1, 0, 2)
            layer_cache = cache["layers"][index]
            layer_cache["k"][:, position:position + 1, :] = k
            layer_cache["v"][:, position:position + 1, :] = v
            keys = layer_cache["k"][:, :position + 1, :]
            values = layer_cache["v"][:, :position + 1, :]
            scores = (q @ keys.transpose(0, 2, 1)) / np.sqrt(head_dim)
            context = _softmax(scores) @ values
            context_flat = context.transpose(1, 0, 2).reshape(1, dim)
            residual2 = residual1 + context_flat @ block["wo"]
            norm2 = _norm(residual2, self.config.norm_eps)
            hidden, _ = gelu_tanh_forward(norm2 @ block["w1"] + block["b1"])
            x = residual2 + hidden @ block["w2"] + block["b2"]

        features = _norm(x, self.config.norm_eps)
        logits = features @ self.lm_head
        cache["length"] = position + 1
        return logits[0], cache

    def forward_features(self, token_ids):
        return self.forward_with_cache(token_ids)[1][3]

    def forward(self, token_ids):
        return self.forward_with_cache(token_ids)[0]

    def parameters(self):
        return {"token_embedding": self.token_embedding,
                "position_embedding": self.position_embedding,
                "lm_head": self.lm_head, "blocks": self.blocks}

    def backward(self, grad_logits, cache):
        ids, caches, final_x, features, final_inv = cache
        grad_logits = np.asarray(grad_logits, dtype=np.float32)
        expected = (len(ids), self.config.vocab_size)
        if grad_logits.shape != expected:
            raise ValueError(f"grad_logits must have shape {expected}")
        grads = {"token_embedding": np.zeros_like(self.token_embedding),
                 "position_embedding": np.zeros_like(self.position_embedding),
                 "lm_head": features.T @ grad_logits, "blocks": []}
        grad_x = rms_norm_backward(grad_logits @ self.lm_head.T, final_x, final_inv)
        for index in range(len(self.blocks) - 1, -1, -1):
            block = self.blocks[index]
            (residual1, norm1, inv1, q, k, v, attn, context,
             context_flat, residual2, norm2, inv2, pre_gelu,
             tanh_inner, gelu) = caches[index]
            gb = {name: np.zeros_like(value) for name, value in block.items()}

            grad_mlp = grad_x
            grad_gelu = grad_mlp @ block["w2"].T
            gb["w2"] = gelu.T @ grad_mlp
            gb["b2"] = grad_mlp.sum(axis=0)
            grad_pre = gelu_tanh_backward(grad_gelu, pre_gelu, tanh_inner)
            gb["w1"] = norm2.T @ grad_pre
            gb["b1"] = grad_pre.sum(axis=0)
            grad_norm2 = grad_pre @ block["w1"].T
            grad_residual2 = grad_x + rms_norm_backward(grad_norm2, residual2, inv2)

            grad_context_flat = grad_residual2 @ block["wo"].T
            gb["wo"] = context_flat.T @ grad_residual2
            heads, length, head_dim = q.shape
            grad_context = grad_context_flat.reshape(length, heads, head_dim).transpose(1, 0, 2)
            grad_attn = grad_context @ v.transpose(0, 2, 1)
            grad_v = attn.transpose(0, 2, 1) @ grad_context
            grad_scores = softmax_backward(grad_attn, attn)
            scale = np.sqrt(head_dim)
            grad_q = (grad_scores @ k) / scale
            grad_k = (grad_scores.transpose(0, 2, 1) @ q) / scale
            grad_q = grad_q.transpose(1, 0, 2).reshape(length, self.config.d_model)
            grad_k = grad_k.transpose(1, 0, 2).reshape(length, self.config.d_model)
            grad_v = grad_v.transpose(1, 0, 2).reshape(length, self.config.d_model)
            gb["wq"] = norm1.T @ grad_q
            gb["wk"] = norm1.T @ grad_k
            gb["wv"] = norm1.T @ grad_v
            grad_norm1 = grad_q @ block["wq"].T + grad_k @ block["wk"].T + grad_v @ block["wv"].T
            grad_x = grad_residual2 + rms_norm_backward(grad_norm1, residual1, inv1)
            grads["blocks"].insert(0, gb)
        np.add.at(grads["token_embedding"], ids, grad_x)
        grads["position_embedding"][:len(ids)] += grad_x
        return grads

    def save(self, path):
        payload = {"token_embedding": self.token_embedding,
                   "position_embedding": self.position_embedding,
                   "lm_head": self.lm_head,
                   "config_json": np.asarray(json.dumps(self.config.__dict__))}
        for i, block in enumerate(self.blocks):
            for name, value in block.items():
                payload[f"block_{i}_{name}"] = value
        atomic_savez(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            config = ModelConfig(**json.loads(str(data["config_json"].item())))
            model = cls(config)
            model.token_embedding = data["token_embedding"].copy()
            model.position_embedding = data["position_embedding"].copy()
            model.lm_head = data["lm_head"].copy()
            for i, block in enumerate(model.blocks):
                for name in block:
                    block[name] = data[f"block_{i}_{name}"].copy()
        return model
