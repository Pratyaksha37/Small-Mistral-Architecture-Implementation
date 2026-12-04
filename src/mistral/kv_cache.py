from dataclasses import dataclass
import torch
from .config import ModelConfig


@dataclass
class LayerCache:
    key: torch.Tensor
    value: torch.Tensor
    positions: torch.Tensor

    @property
    def start_position(self):
        return int(self.positions[0])


class KVCache:
    """Mutable state for one model and one contiguous sequence batch.

    Reset between independent prompts. No padding or per-row positions.
    """
    def __init__(self, config: ModelConfig):
        self.config = config
        self.layers = [None] * config.num_layers
        self.next_position = 0
        self.batch_size = None
        self.owner = None

    def reset(self):
        self.layers = [None] * self.config.num_layers
        self.next_position = 0
        self.batch_size = None
        self.owner = None

    def update(self, layer, key, value, end_position):
        count = min(key.shape[-2], self.config.sliding_window)
        # Clone so a small cache does not retain a full prompt's backing storage.
        self.layers[layer] = LayerCache(key[..., -count:, :].clone(),
                                       value[..., -count:, :].clone(),
                                       torch.arange(end_position - count, end_position, device=key.device))
