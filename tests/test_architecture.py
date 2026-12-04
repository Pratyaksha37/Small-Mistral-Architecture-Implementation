import math
import unittest
import torch
from mistral import ModelConfig, MistralModel, KVCache, generate
from mistral.attention import GroupedQueryAttention, sliding_window_mask
from mistral.decoder import DecoderBlock
from mistral.swiglu import SwiGLU

# Single-process, single-thread tests; no third-party test runner required.
torch.set_num_threads(1)


def small_config(**kwargs):
    values = dict(vocab_size=32, hidden_size=16, num_layers=2, num_query_heads=4,
                  num_kv_heads=2, intermediate_size=24, sliding_window=4)
    values.update(kwargs)
    return ModelConfig(**values)


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.guard = torch.inference_mode()
        self.guard.__enter__()
        self.addCleanup(self.guard.__exit__, None, None, None)

    def assert_tensor(self, tensor, shape):
        self.assertEqual(tuple(tensor.shape), shape)
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tensor).all())

    def test_mask_boundaries_and_offset(self):
        mask = sliding_window_mask(torch.tensor([8, 9, 10]), torch.arange(5, 12), 3)
        expected = torch.tensor([[0, 1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 1, 0, 0],
                                 [0, 0, 0, 1, 1, 1, 0]], dtype=torch.bool)
        self.assertTrue(torch.equal(mask, expected))

    def test_attention_independent_dense_reference(self):
        c = small_config()
        attention = GroupedQueryAttention(c)
        x = torch.randn(1, 9, c.hidden_size)
        result = attention(x, start_position=13)
        def project(proj, heads):
            return proj(x).reshape(1, 9, heads, c.head_dim).transpose(1, 2)
        # Scalar rotation reference deliberately does not call production RoPE.
        def rotate(tensor):
            rotated = torch.empty_like(tensor)
            half = c.head_dim // 2
            for t in range(9):
                for d in range(half):
                    angle = (13 + t) / c.rope_theta ** (2 * d / c.head_dim)
                    first, second = tensor[..., t, d], tensor[..., t, d + half]
                    rotated[..., t, d] = first * math.cos(angle) - second * math.sin(angle)
                    rotated[..., t, d + half] = first * math.sin(angle) + second * math.cos(angle)
            return rotated
        q = rotate(project(attention.q_proj, c.num_query_heads))
        k = rotate(project(attention.k_proj, c.num_kv_heads))
        v = project(attention.v_proj, c.num_kv_heads)
        expected_heads = torch.zeros(1, 9, c.num_query_heads, c.head_dim)
        for h in range(c.num_query_heads):
            kv_head = h // (c.num_query_heads // c.num_kv_heads)
            for i in range(9):
                allowed = [j for j in range(9) if i - c.sliding_window < j <= i]
                scores = torch.tensor([sum(float(q[0, h, i, d]) * float(k[0, kv_head, j, d])
                                           for d in range(c.head_dim)) / math.sqrt(c.head_dim)
                                       for j in allowed], dtype=torch.float64)
                weights = scores.softmax(-1)
                for d in range(c.head_dim):
                    expected_heads[0, i, h, d] = sum(float(weights[t]) * float(v[0, kv_head, j, d])
                                                    for t, j in enumerate(allowed))
        expected = expected_heads.reshape(1, 9, 16) @ attention.o_proj.weight.T
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        self.assert_tensor(result, (1, 9, 16))

    def test_attention_outside_window_inaccessible(self):
        attention = GroupedQueryAttention(small_config())
        x = torch.randn(1, 9, 16)
        baseline = attention(x)
        changed = x.clone()
        changed[:, :5] += 100
        torch.testing.assert_close(attention(changed)[:, -1], baseline[:, -1], atol=0, rtol=0)

    def test_swiglu_reference(self):
        mlp = SwiGLU(small_config())
        x = torch.randn(1, 5, 16)
        gate = x @ mlp.gate_proj.weight.T
        expected = ((gate * torch.sigmoid(gate)) * (x @ mlp.up_proj.weight.T)) @ mlp.down_proj.weight.T
        torch.testing.assert_close(mlp(x), expected, atol=1e-5, rtol=1e-5)
        self.assert_tensor(mlp(x), (1, 5, 16))

    def test_decoder_residual_reference(self):
        block = DecoderBlock(small_config())
        x = torch.randn(1, 7, 16)
        first = x + block.attention(block.attention_norm(x))
        expected = first + block.mlp(block.mlp_norm(first))
        torch.testing.assert_close(block(x), expected, atol=1e-5, rtol=1e-5)
        self.assert_tensor(block(x), (1, 7, 16))

    def test_model_causality_and_shape(self):
        model = MistralModel(small_config())
        tokens = torch.randint(0, 32, (1, 12))
        original = model(tokens)
        tokens[:, 6:] = (tokens[:, 6:] + 1) % 32
        torch.testing.assert_close(model(tokens)[:, :6], original[:, :6], atol=0, rtol=0)
        self.assert_tensor(original, (1, 12, 32))
        self.assertFalse(original.requires_grad)

    def test_cache_token_and_chunk_equivalence(self):
        model = MistralModel(small_config())
        tokens = torch.randint(0, 32, (1, 23))
        reference = model(tokens)
        for chunks in ([1] * 23, [2, 3, 11, 7], [17, 6], [23]):
            cache = KVCache(model.config)
            outputs = []
            offset = 0
            for size in chunks:
                outputs.append(model(tokens[:, offset:offset + size], cache))
                offset += size
                self.assertEqual(cache.next_position, offset)
                for state in cache.layers:
                    self.assertEqual(state.key.shape[-2], min(offset, 4))
                    self.assertEqual(state.start_position, max(0, offset - 4))
                    self.assertEqual(state.key.untyped_storage().nbytes(), state.key.numel() * 4)
                    self.assert_tensor(state.key, (1, 2, min(offset, 4), 4))
                    self.assertTrue(torch.isfinite(state.value).all())
            torch.testing.assert_close(torch.cat(outputs, dim=1), reference, atol=1e-5, rtol=1e-5)

    def test_window_one_cache(self):
        model = MistralModel(small_config(sliding_window=1))
        tokens = torch.tensor([[1, 2, 3, 4]])
        cache = KVCache(model.config)
        cached = torch.cat([model(tokens[:, i:i+1], cache) for i in range(4)], dim=1)
        torch.testing.assert_close(cached, model(tokens), atol=1e-5, rtol=1e-5)

    def test_cache_reset_and_validation(self):
        model = MistralModel(small_config())
        cache = KVCache(model.config)
        tokens = torch.tensor([[1, 2]])
        first = model(tokens, cache)
        with self.assertRaises(ValueError):
            model(tokens, cache, start_position=0)
        with self.assertRaises(ValueError):
            model(tokens.expand(2, -1), cache)
        cache.reset()
        torch.testing.assert_close(first, model(tokens, cache), atol=0, rtol=0)
        for bad in (torch.tensor([[32]]), torch.empty(1, 0, dtype=torch.long), torch.ones(1, 2)):
            with self.assertRaises(ValueError):
                model(bad)

    def test_generation_equivalence_repeatability_eos(self):
        model = MistralModel(small_config())
        model.lm_head.weight.mul_(4)  # Sharpen this deterministic fixture only.
        for length in (2, 11):
            prompt = torch.arange(length).unsqueeze(0) % 32
            # Certify every argmax before requiring exact generated token IDs.
            prefix = prompt.clone()
            cache = KVCache(model.config)
            for step in range(10):
                full = model(prefix)[:, -1]
                incremental = model(prefix if step == 0 else prefix[:, -1:], cache)[:, -1]
                torch.testing.assert_close(incremental, full, atol=1e-5, rtol=1e-5)
                for logits in (full, incremental):
                    top = logits.topk(2, dim=-1).values
                    error_bound = 1e-5 + 1e-5 * logits.abs().max().item()
                    self.assertGreater((top[:, 0] - top[:, 1]).min().item(), 2 * error_bound)
                prefix = torch.cat((prefix, full.argmax(-1, keepdim=True)), dim=1)
            cached = generate(model, prompt, 10)
            self.assertTrue(torch.equal(cached, generate(model, prompt, 10, use_cache=False)))
            self.assertTrue(torch.equal(cached, generate(model, prompt, 10)))
            self.assertTrue(torch.equal(prompt, generate(model, prompt, 0)))
            first_token = cached[0, length].item()
            for mode in (True, False):
                stopped = generate(model, prompt, 10, eos_token_id=first_token, use_cache=mode)
                self.assertEqual(stopped.shape[1], length + 1)
                self.assertTrue(torch.equal(stopped, cached[:, :length + 1]))
        with self.assertRaises(ValueError):
            generate(model, prompt, -1)

    def test_256_token_context(self):
        model = MistralModel(small_config(sliding_window=64))
        tokens = torch.arange(256).unsqueeze(0) % 32
        expected = model(tokens)
        cache = KVCache(model.config)
        actual = torch.cat([model(part, cache) for part in tokens.split(31, dim=1)], dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


    def test_exhaustive_window_eight_boundaries(self):
        window = 8
        positions = torch.arange(19, 44)
        actual = sliding_window_mask(positions, positions, window)
        for qi, i in enumerate(positions.tolist()):
            for kj, j in enumerate(positions.tolist()):
                self.assertEqual(actual[qi, kj].item(), i - window < j <= i)
        for qi in range(window, len(positions)):
            self.assertTrue(actual[qi, qi - (window - 1)])
            self.assertFalse(actual[qi, qi - window])

    def test_batch_two_and_positions_after_rollover(self):
        model = MistralModel(small_config(sliding_window=8))
        tokens = torch.randint(0, 32, (2, 35))
        full = model(tokens)
        cache = KVCache(model.config)
        parts = []
        offset = 0
        for chunk in tokens.split(3, dim=1):
            parts.append(model(chunk, cache))
            offset += chunk.shape[1]
            for layer in cache.layers:
                self.assertLessEqual(layer.key.shape[-2], 8)
                self.assertTrue(torch.equal(layer.positions, torch.arange(max(0, offset - 8), offset)))
        torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)
        for row in range(2):
            torch.testing.assert_close(model(tokens[row:row+1]), full[row:row+1], atol=1e-5, rtol=1e-5)
        self.assert_tensor(full, (2, 35, 32))

    def test_no_linear_bias_and_untied_embeddings(self):
        model = MistralModel(small_config())
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                self.assertIsNone(module.bias)
        self.assertNotEqual(model.embedding.weight.data_ptr(), model.lm_head.weight.data_ptr())
