import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    """Split-half rotary convention (HF/Mistral); positions are absolute token indices."""
    def __init__(self, head_dim, theta=10000.0):
        super().__init__()
        self.register_buffer("inv_freq", theta ** (-torch.arange(0, head_dim, 2).float() / head_dim))

    def forward(self, x, positions):
        angles = positions.float()[:, None] * self.inv_freq[None, :]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        first, second = x.chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
