# Architecture

Token IDs → learned embeddings → decoder blocks → RMSNorm → untied vocabulary
projection. Linear projections have no biases. No dropout or learned positional
embeddings are used. The public model forward always runs under inference mode;
its parameters have gradients disabled.

Each block applies pre-norm attention with a residual connection, then pre-norm
SwiGLU with a residual connection:

```
h = x + attention(RMSNorm(x))
y = h + down(SiLU(gate(RMSNorm(h))) * up(RMSNorm(h)))
```

RMSNorm divides each hidden vector by sqrt(mean(x²) + epsilon) and applies a learned
scale. RoPE uses the HF/Mistral split-half convention: coordinate i is paired
with i + head_dim/2 and rotated by position / theta^(2i/head_dim). Query and key
vectors rotate; values do not. Shifting both q and k positions equally preserves
their dot product; it depends on their relative position. Existing weights using
the earlier interleaved convention require Q/K projection permutation before reuse.

GQA has four query heads and two KV heads by default. Consecutive groups of query
heads share one key/value head: query head h maps to
`h // (num_query_heads // num_kv_heads)`. Attention uses dot products divided by sqrt(head_dim),
then softmax and a weighted value sum. For query at absolute position p, permitted
keys satisfy `p - window < key_position <= p`. A window of 64 includes the query
itself and up to 63 preceding tokens. The implementation slices these entries
before computing scores, so future/masked keys never enter softmax.

## Cache positions and eviction

Each layer stores post-RoPE keys, values, and an explicit int64 vector of their
absolute positions. This is a chronological rolling buffer of capacity W, not a
physical circular array; rollover drops the oldest entries without wrapping
absolute positions. `start_position` is derived from the first stored position. `KVCache.next_position` advances once per model call. Cache calls must be
contiguous from zero; uncached forward also accepts a nonnegative `start_position`.
Reset state between prompts; do not reuse a cache with changed weights or device.

A chunk first combines prior cached K/V with all new K/V, then computes every query
against its own valid window. Eviction happens after all queries in that chunk
have attended. Evicting first would incorrectly discard keys needed by early
queries in a long chunk. At most `window` entries per layer survive the call;
cloning the retained slice releases the full chunk's backing storage. One retained
entry is redundant for the next query but simplifies the capacity convention.

Absolute positions continue increasing after eviction. They never wrap with the
cache index. Hidden states are not recomputed from just the retained window:
stacked layers can carry information beyond a single layer's window. The uncached
generation reference therefore recomputes the entire prefix. For example, with
W=8, a second-layer query at i can read the first-layer state at i-7, which itself
read input at i-14. Across L layers the potential receptive field reaches back
L*(W-1) positions. The window limits direct edges, not total information reach.

## Memory and tradeoffs

Persistent KV storage is `2 * layers * batch * KV_heads * window * head_dim * 4`
bytes in float32: 65,536 bytes by default, plus 1,024 bytes of int64 positions. Parameters use 1,706,496 bytes.
Temporary K/V and hidden activations grow linearly with chunk length; scores for
one query use at most `batch * query_heads * window` floats. Vocabulary logits
still scale with input length and vocabulary size. Python loops favor clarity and
bounded score storage over throughput. The independent attention reference uses scalar per-head/per-position loops;
the optional tiny HF eager reference allocates dense attention matrices. No fused attention dependency or production tokenizer is used.

## Reference parity

The optional test copies every model parameter into a configuration-created
Hugging Face `MistralForCausalLM`, using eager attention and identical dimensions,
RoPE, epsilon, window, and untied embeddings. Both full and chunked local logits
are compared to HF full-forward logits. Incremental logits are also checked against HF with its cache enabled. No model download is involved. See the
[HF Mistral reference](https://huggingface.co/docs/transformers/v4.53.2/model_doc/mistral).
