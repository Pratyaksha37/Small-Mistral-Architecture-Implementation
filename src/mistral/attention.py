import math
import torch
from torch import nn
from .rope import RotaryEmbedding


def sliding_window_mask(query_positions, key_positions, window):
    distance = query_positions[:, None] - key_positions[None, :]
    return (distance >= 0) & (distance < window)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.rope = RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(self, x, start_position=0, cache=None, layer_index=0):
        c = self.config
        batch, length, _ = x.shape
        def split(proj, heads):
            return proj(x).view(batch, length, heads, c.head_dim).transpose(1, 2)
        positions = torch.arange(start_position, start_position + length, device=x.device)
        q = self.rope(split(self.q_proj, c.num_query_heads), positions)
        k = self.rope(split(self.k_proj, c.num_kv_heads), positions)
        v = split(self.v_proj, c.num_kv_heads)
        key_start = start_position
        if cache is not None and cache.layers[layer_index] is not None:
            previous = cache.layers[layer_index]
            key_start = previous.start_position
            k = torch.cat((previous.key, k), dim=-2)
            v = torch.cat((previous.value, v), dim=-2)
        groups = c.num_query_heads // c.num_kv_heads
        outputs = []
        # Slice each causal window directly: no T x T score or mask allocation.
        for i in range(length):
            end = start_position + i - key_start + 1
            begin = max(0, end - c.sliding_window)
            keys = k[:, :, begin:end].repeat_interleave(groups, dim=1)
            values = v[:, :, begin:end].repeat_interleave(groups, dim=1)
            scores = q[:, :, i:i + 1] @ keys.transpose(-1, -2) / math.sqrt(c.head_dim)
            outputs.append(scores.softmax(dim=-1) @ values)
        if cache is not None:
            cache.update(layer_index, k, v, start_position + length)
        output = torch.cat(outputs, dim=2).transpose(1, 2).reshape(batch, length, c.hidden_size)
        return self.o_proj(output)
