"""Optional offline reference-implementation parity; no from_pretrained calls."""
import importlib.util
import os
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from mistral import ModelConfig, MistralModel, KVCache


@unittest.skipUnless(importlib.util.find_spec("transformers"), "install the optional parity extra")
class HFParityTests(unittest.TestCase):
    @torch.inference_mode()
    def test_tiny_mistral_eager_logits(self):
        from transformers import MistralConfig, MistralForCausalLM
        torch.set_num_threads(1)
        torch.manual_seed(17)
        c = ModelConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                        num_layers=2, num_query_heads=4, num_kv_heads=2, sliding_window=8,
                        rope_theta=256.0, rms_norm_eps=1e-3)
        ours = MistralModel(c)
        config = MistralConfig(vocab_size=c.vocab_size, hidden_size=c.hidden_size,
                               intermediate_size=c.intermediate_size, num_hidden_layers=c.num_layers,
                               num_attention_heads=c.num_query_heads, num_key_value_heads=c.num_kv_heads,
                               head_dim=c.head_dim, sliding_window=c.sliding_window,
                               max_position_embeddings=128, rms_norm_eps=c.rms_norm_eps,
                               rope_theta=c.rope_theta, hidden_act="silu", attention_dropout=0.0,
                               tie_word_embeddings=False)
        config._attn_implementation = "eager"
        reference = MistralForCausalLM(config).eval().requires_grad_(False)
        weights = {"model.embed_tokens.weight": ours.embedding.weight,
                   "model.norm.weight": ours.norm.weight, "lm_head.weight": ours.lm_head.weight}
        for i, layer in enumerate(ours.layers):
            prefix = f"model.layers.{i}."
            weights[prefix + "input_layernorm.weight"] = layer.attention_norm.weight
            weights[prefix + "post_attention_layernorm.weight"] = layer.mlp_norm.weight
            for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
                weights[prefix + f"self_attn.{projection}.weight"] = getattr(layer.attention, projection).weight
            for projection in ("gate_proj", "up_proj", "down_proj"):
                weights[prefix + f"mlp.{projection}.weight"] = getattr(layer.mlp, projection).weight
        reference.load_state_dict(weights, strict=True)
        for length in (3, 8, 9, 25):
            tokens = torch.randint(0, c.vocab_size, (2, length))
            expected = reference(tokens, use_cache=False).logits
            torch.testing.assert_close(ours(tokens), expected, atol=1e-5, rtol=1e-5)
            cache = KVCache(c)
            chunked = torch.cat([ours(part, cache) for part in tokens.split(3, dim=1)], dim=1)
            torch.testing.assert_close(chunked, expected, atol=1e-5, rtol=1e-5)

        # Decode through the first eviction one token at a time, then send a
        # chunk longer than the window into both already-populated caches.
        tokens = torch.randint(0, c.vocab_size, (2, 25))
        expected = reference(tokens, use_cache=False).logits
        local_cache = KVCache(c)
        hf_cache = None
        offset = 0
        for size in (7, 1, 1, 12, 3, 1):
            end = offset + size
            part = tokens[:, offset:end]
            with self.subTest(start=offset, end=end):
                hf_step = reference(part, past_key_values=hf_cache, use_cache=True)
                hf_cache = hf_step.past_key_values
                self.assertIsNotNone(hf_cache)
                actual = ours(part, local_cache)
                torch.testing.assert_close(actual, hf_step.logits, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(actual, expected[:, offset:end], atol=1e-5, rtol=1e-5)
                for layer in local_cache.layers:
                    self.assertTrue(torch.equal(layer.positions, torch.arange(max(0, end - 8), end)))
            offset = end
        self.assertEqual(offset, tokens.size(1))
