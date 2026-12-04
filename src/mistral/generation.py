import torch
from .kv_cache import KVCache


@torch.inference_mode()
def generate(model, prompt, max_new_tokens=16, eos_token_id=None, use_cache=True):
    """Return prompt plus greedy tokens; generation intentionally supports batch 1."""
    if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] == 0:
        raise ValueError("generation requires a nonempty batch-1 prompt")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if eos_token_id is not None and (type(eos_token_id) is not int or not 0 <= eos_token_id < model.config.vocab_size):
        raise ValueError("invalid eos_token_id")
    result = prompt.clone()
    if max_new_tokens == 0:
        return result
    cache = KVCache(model.config) if use_cache else None
    logits = model(result, cache=cache)
    for i in range(max_new_tokens):
        token = logits[:, -1].argmax(-1, keepdim=True)
        result = torch.cat((result, token), dim=1)
        if eos_token_id is not None and token.item() == eos_token_id:
            break
        if i + 1 < max_new_tokens:
            logits = model(token, cache=cache) if use_cache else model(result)
    return result
