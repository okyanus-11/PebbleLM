from dataclasses import asdict, dataclass
import json
from pathlib import Path

@dataclass
class ModelConfig:
    vocab_size: int = 259
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    max_seq_len: int = 128
    norm_eps: float = 1e-5
    seed: int = 42

    def validate(self):
        if self.vocab_size < 259:
            raise ValueError("vocab_size must be at least 259")
        if min(self.d_model, self.n_heads, self.n_layers, self.d_ff, self.max_seq_len) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        obj = cls(**json.loads(Path(path).read_text(encoding="utf-8")))
        obj.validate()
        return obj
