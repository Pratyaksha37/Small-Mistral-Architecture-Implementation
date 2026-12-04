# Limitations

- Random weights only. No official Mistral checkpoints, language quality,
  perplexity claims, training, finetuning, serving, or GPU benchmarks.
- CPU float32 is the validated runtime. Other devices/dtypes are not validated.
- Greedy generation supports a single unpadded sequence; forward can process
  equally sized unpadded batches. No padding masks, beam search, sampling, or
  variable per-row positions. Token display is a synthetic ID mapping.
- Cache state belongs to a single model, batch size, and contiguous prefix.
  Reset after a failed partial forward, weight mutation, or device/dtype move.
  Caches are mutable and not safe for concurrent calls.
- Uncached generation recomputes the full prefix at each step. Per-query
  attention scores are bounded by the window, while returned logits grow
  with sequence length and vocabulary size.
- RoPE uses float32 positions, which lose precision at very large offsets.
  The longest sequence covered by the test suite is 256 tokens.
- Window locality applies per attention layer. Earlier tokens can influence
  later positions indirectly through stacked layers, so model-wide influence
  need not stop at exactly one window.
- The smoke script uses the Unix `resource` module for peak RSS reporting.
  The library itself does not depend on that module.
