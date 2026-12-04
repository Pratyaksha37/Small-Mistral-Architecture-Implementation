# Validation

Validated locally on December 4, 2026, using Python 3.14.2, PyTorch 2.11.0,
Transformers 4.57.6, CPU float32, one execution thread. No network, pretrained weights, or GPU were used.

## Automated suite

Command: `OMP_NUM_THREADS=1 PYTHONPATH=src python3 -m unittest discover -s tests -v`

**Result: 19 tests passed, no skips**, test execution time approximately 2.428 seconds
(excludes Python/PyTorch startup; includes HF import). A separate memory-profiled
run also passed all 19 tests, with peak process RSS of **423.7 MiB**.

| Coverage | Evidence |
| --- | --- |
| Configuration | Divisibility, even head width, positive integer dimensions, finite constants |
| RMSNorm | Independent equation, learned scaling, zero input |
| RoPE | Split-half scalar sine/cosine reference; norm preservation; relative-position dot-product property |
| GQA | Naive per-head/per-position scalar dot and value sums; independent scalar RoPE; explicit head mapping |
| Sliding window | Exhaustive W=8 offset mask, explicit W-1/W boundaries; perturbed out-of-window input cannot affect a single attention layer's final output |
| SwiGLU and decoder | Direct matrix/sigmoid formula and residual composition |
| Model | Shape/dtype/finite outputs, gradients disabled, future tokens cannot change earlier logits |
| Cache | Every-token and uneven chunks, prefill longer than window, position tracking, capacity and backing-storage bounds, reset, window=1, batch=2 and exact absolute positions after repeated rollover |
| Longer context | 256 tokens, window=64, chunk size 31, cached/full logit comparison |
| Generation | Short and window-crossing prompts; exact cached/uncached IDs; repeatability; zero new tokens; EOS in both modes; top-1 margin certified at every step |
| HF eager parity | Copied random weights, batch=2, lengths 3/8/9/25, W=8, full and chunked local logits |
| Architecture contract | All linear biases absent; embedding/output storage untied |

Numerical comparisons use float32 `atol=1e-5, rtol=1e-5`; no looser accumulated
operation tolerance was necessary. Causality and inaccessible-key perturbation
tests require exact equality. Greedy fixtures scale the output head by four. Before requiring exact greedy IDs,
each step checks both cached and uncached top-1 margins exceed twice
`1e-5 + 1e-5 * max(abs(logits))`. Scaling alone does not guarantee a robust argmax;
the explicit margin assertions are essential. Norm-preservation
uses PyTorch's float32 default close tolerance. Tests use deterministic seeds and
small fixtures; module outputs include shape, dtype, and finite-value checks.

## Default-model smoke test

Command: `python3 scripts/smoke_test.py`

**PASS.** Default configuration: 426,624 parameters. A 70-token prompt crosses
the 64-token window, with 17-token chunks for the cache/logit comparison and eight
new greedy tokens for generation. Maximum absolute cached/chunked logit error:
**1.67e-06**. Cached/uncached IDs and repeated generation match exactly.
Minimum certified top-1 margin: **0.0374637** across all eight steps in both paths.
Peak process RSS measured via `resource.getrusage`: **210.4 MiB**, including the
PyTorch runtime. This is process memory, not total system usage or a hard limit.

Results establish mathematical and miniature implementation consistency, not
checkpoint parity or useful natural-language quality. Platform/library changes
can alter random initialization, rounding, and peak memory.

## Optional dependency behavior

The ordinary suite has 18 tests plus one optional HF parity test. Without
Transformers, parity is reported as skipped rather than passed. The tested optional
extra is described in README; no dependency install occurs during testing.
Reference parity uses strict weight loading, eager attention, FP32, and the same
1e-5 absolute/relative tolerance. This is reference-implementation parity, not
an official-checkpoint reproduction.

## Deliberate bug checks

Each run started from a fresh temporary copy of the source and tests. Only the
listed behavior changed. All 19 tests ran for each mutation.

| Mutation in the implementation | Failures reported by unittest | What detected it |
| --- | ---: | --- |
| Include the key at distance W in the attention slice | 3 | Perturbing the excluded token changed the query output. The independent attention reference and HF logits also disagreed. |
| Rotate adjacent coordinate pairs instead of split halves | 3 | The scalar RoPE reference, independent attention reference, and HF logits disagreed. The relative-position property alone still passed under this convention. |
| Use `repeat` for both K and V, mapping four query heads to KV heads 0,1,0,1 | 2 | The explicit per-head reference and HF logits detected the incorrect grouping. |
| Retain W+1 cache entries per layer | 6 | Two cache tests failed, plus four position subtests in the HF comparison. The first position failure occurred at token 9 with W=8. The logits still agreed because attention sliced the extra key away. |

## CPU continuous integration

The [GitHub Actions workflow](../.github/workflows/cpu-parity.yml) runs the suite
and smoke test on pushes, pull requests, and manual dispatch. It installs the CPU
build of PyTorch 2.11.0 and the parity extra, which pins Transformers to 4.57.6.
Skipped tests fail the CI job. The HF fixture explicitly sets W=8, RoPE theta=256,
and RMSNorm epsilon=0.001 and compares local cached logits against both cached and
full HF forwards.
