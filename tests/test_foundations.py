import math
import unittest
import torch
from mistral.config import ModelConfig
from mistral.rmsnorm import RMSNorm
from mistral.rope import RotaryEmbedding


class FoundationsTests(unittest.TestCase):
    @torch.inference_mode()
    def test_rmsnorm_reference(self):
        torch.manual_seed(1)
        x = torch.randn(1, 7, 16)
        norm = RMSNorm(16)
        norm.weight.copy_(torch.linspace(0.5, 1.5, 16))
        expected = x / (x.square().sum(-1, keepdim=True) / 16 + 1e-5).sqrt() * norm.weight
        result = norm(x)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        self.assertEqual(result.shape, x.shape)
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(norm(torch.zeros_like(x))).all())

    @torch.inference_mode()
    def test_rope_reference_offset(self):
        torch.manual_seed(2)
        x = torch.randn(1, 2, 3, 8)
        positions = torch.arange(17, 20)
        result = RotaryEmbedding(8)(x, positions)
        expected = torch.empty_like(x)
        for t, p in enumerate(positions):
            for i in range(4):
                angle = p.item() / (10000 ** (2 * i / 8))
                a, b = x[:, :, t, i], x[:, :, t, i + 4]
                expected[:, :, t, i] = a * math.cos(angle) - b * math.sin(angle)
                expected[:, :, t, i + 4] = a * math.sin(angle) + b * math.cos(angle)
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.square().sum(-1), x.square().sum(-1))
        self.assertEqual(result.dtype, x.dtype)
        self.assertTrue(torch.isfinite(result).all())

    def test_config_validation(self):
        self.assertEqual(ModelConfig().head_dim, 32)
        for kwargs in ({"hidden_size": 7}, {"num_kv_heads": 3}, {"hidden_size": 12},
                       {"sliding_window": 0}, {"num_layers": True}, {"rope_theta": float("nan")}):
            with self.assertRaises(ValueError):
                ModelConfig(**kwargs)


    @torch.inference_mode()
    def test_rope_relative_dot_product(self):
        torch.manual_seed(13)
        q, k = torch.randn(2, 1, 3, 8), torch.randn(2, 1, 3, 8)
        rope = RotaryEmbedding(8)
        for m, n in ((0, 0), (2, 7), (19, 3), (63, 71)):
            def rotated_dot(a, b):
                return (rope(q, torch.tensor([a])) * rope(k, torch.tensor([b]))).sum(-1)
            baseline = rotated_dot(m, n)
            for shift in (1, 8, 101):
                torch.testing.assert_close(rotated_dot(m + shift, n + shift), baseline,
                                           atol=1e-5, rtol=1e-5)
