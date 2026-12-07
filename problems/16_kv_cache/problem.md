# 16 · KV cache for chunked decoding
<!-- lib: torch | minutes: 30 | level: 3 -->

Implement `cached_attention(q, k_new, v_new, past=None)`. Each call receives Q, K, and V for the new tokens. Use the previous call's cache to compute causal self-attention for **every query in the new chunk**.

- The new tensors have shape `(B, H, T, D)`, where `T >= 1`. Q and K already include position information.
- On the first call, `past=None`. On subsequent calls, `past=(k_old, v_old)`, where both tensors have shape `(B, H, P, D)` and `P` is the prefix length.
- Return `(out, (k_all, v_all))`. The output has shape `(B, H, T, D)`. Each updated cache tensor has shape `(B, H, P+T, D)` and stores tokens in chronological order. Other decoding branches must still be able to reuse the original cache.
- Scale the dot products by `1/sqrt(D)`. Compute scores only for the new queries. Support a full prompt, single-token decoding, and multi-token chunks. Build the causal mask and apply softmax yourself.

**Example.** A prefix of three tokens is followed by two new tokens. The first new query can see keys 0–3 and the second can see keys 0–4. If all queries and keys are zero and the scalar values are 1 through 5, the two outputs should be 2.5 and 3.

**Follow-up.** During single-token decoding, what gets copied each time you grow the cache with `torch.cat`? How could you avoid those copies if you knew the maximum context length in advance?
