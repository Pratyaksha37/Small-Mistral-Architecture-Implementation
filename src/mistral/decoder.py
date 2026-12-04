from torch import nn
from .rmsnorm import RMSNorm
from .attention import GroupedQueryAttention
from .swiglu import SwiGLU


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLU(config)

    def forward(self, x, start_position=0, cache=None, layer_index=0):
        x = x + self.attention(self.attention_norm(x), start_position, cache, layer_index)
        return x + self.mlp(self.mlp_norm(x))
