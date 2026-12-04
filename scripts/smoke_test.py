"""Offline CPU smoke test. Run directly from any working directory."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import resource
import torch
from mistral import MistralModel, KVCache, generate


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with torch.inference_mode():
        model = MistralModel()
        model.lm_head.weight.mul_(4)  # Sharpen the deterministic demo fixture.
        # Cross the default 64-token window during both prefill and generation.
        prompt = torch.arange(70).unsqueeze(0) % model.config.vocab_size
        cache = KVCache(model.config)
        full = model(prompt)
        chunked = torch.cat([model(part, cache) for part in prompt.split(17, dim=1)], dim=1)
        torch.testing.assert_close(chunked, full, atol=1e-5, rtol=1e-5)
        prefix = prompt.clone()
        margin_cache = KVCache(model.config)
        minimum_margin = float("inf")
        for step in range(8):
            full_step = model(prefix)[:, -1]
            cached_step = model(prefix if step == 0 else prefix[:, -1:], margin_cache)[:, -1]
            torch.testing.assert_close(cached_step, full_step, atol=1e-5, rtol=1e-5)
            for logits in (full_step, cached_step):
                top = logits.topk(2).values
                margin = (top[:, 0] - top[:, 1]).item()
                assert margin > 2 * (1e-5 + 1e-5 * logits.abs().max().item())
                minimum_margin = min(minimum_margin, margin)
            prefix = torch.cat((prefix, full_step.argmax(-1, keepdim=True)), dim=1)
        cached = generate(model, prompt, max_new_tokens=8)
        uncached = generate(model, prompt, max_new_tokens=8, use_cache=False)
        assert torch.equal(cached, uncached)
        assert torch.equal(cached, generate(model, prompt, max_new_tokens=8))
        parameters = sum(p.numel() for p in model.parameters())
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = peak / (1024 ** 2 if sys.platform == "darwin" else 1024)
        print(f"PyTorch {torch.__version__}; CPU float32; threads={torch.get_num_threads()}")
        print(f"Parameters: {parameters:,} ({parameters * 4 / 1024**2:.2f} MiB float32)")
        print(f"Maximum cached/chunked logit error: {(chunked-full).abs().max().item():.3g}")
        print(f"Minimum certified top-1 margin: {minimum_margin:.6g}")
        print("Generated: " + " ".join(f"<tok_{token}>" for token in cached[0, 70:].tolist()))
        print("PASS: cached/uncached greedy IDs match; repeated runs match")
        print(f"Peak process RSS: {peak_mib:.1f} MiB (includes PyTorch runtime)")


if __name__ == "__main__":
    main()
