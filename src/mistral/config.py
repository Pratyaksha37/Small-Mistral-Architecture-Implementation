from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    hidden_size: int = 128
    num_layers: int = 2
    num_query_heads: int = 4
    num_kv_heads: int = 2
    intermediate_size: int = 256
    sliding_window: int = 64
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    def __post_init__(self):
        import math
        for name in ("vocab_size", "hidden_size", "num_layers", "num_query_heads",
                     "num_kv_heads", "intermediate_size", "sliding_window"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_query_heads:
            raise ValueError("hidden_size must be divisible by num_query_heads")
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("num_query_heads must be divisible by num_kv_heads")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        for name in ("rms_norm_eps", "rope_theta"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @property
    def head_dim(self):
        return self.hidden_size // self.num_query_heads
