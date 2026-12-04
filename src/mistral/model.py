import torch
from torch import nn
from .config import ModelConfig
from .decoder import DecoderBlock
from .rmsnorm import RMSNorm


class MistralModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.embedding = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(c) for _ in range(c.num_layers)])
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        self.requires_grad_(False)
        self.eval()

    @torch.inference_mode()
    def forward(self, token_ids, cache=None, start_position=None):
        if token_ids.ndim != 2 or min(token_ids.shape) == 0:
            raise ValueError("token_ids must have nonempty [batch, sequence] shape")
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("token_ids must be integer tensors")
        if (token_ids < 0).any() or (token_ids >= self.config.vocab_size).any():
            raise ValueError("token ID outside vocabulary")
        if start_position is None:
            start_position = cache.next_position if cache is not None else 0
        if type(start_position) is not int or start_position < 0:
            raise ValueError("start_position must be a nonnegative integer")
        if cache is not None:
            if cache.config != self.config or cache.owner not in (None, id(self)):
                raise ValueError("cache belongs to a different model/configuration")
            if cache.batch_size not in (None, token_ids.shape[0]):
                raise ValueError("cache batch size changed; reset cache first")
            if cache.next_position != start_position:
                raise ValueError("cached positions must be contiguous and start at zero")
        x = self.embedding(token_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, start_position, cache, i)
        logits = self.lm_head(self.norm(x))
        if cache is not None:
            cache.next_position = start_position + token_ids.shape[1]
            cache.batch_size = token_ids.shape[0]
            cache.owner = id(self)
        return logits
