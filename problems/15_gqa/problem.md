# 15 · Grouped-query attention (GQA)
<!-- lib: torch | minutes: 25 | level: 2 -->

Implement `grouped_attention(q, k, v, causal=True)`. The inputs have already passed through their linear projections. Return one attention output per query head.

| Tensor | Shape |
|---|---|
| q | (B, Hq, T, D) |
| k, v | (B, Hkv, T, D) |
| Output | (B, Hq, T, D) |

`Hq` is a multiple of `Hkv`. Each KV head serves a **consecutive group** of query heads. For example, with six query heads and two KV heads, query heads 0–2 use KV head 0 and query heads 3–5 use KV head 1.

Compute scaled dot-product attention with scale `1/sqrt(D)`. With `causal=True`, query position `t` can attend to key positions 0 through `t`, inclusive. With `causal=False`, it can attend to every key position.

Use batched tensor operations to process all heads together and preserve autograd. Implement the attention calculation yourself and share K/V across query heads without copying them along the head dimension.

**Follow-up.** Suppose you reduce `Hkv` while keeping `Hq`, `D`, and the context length fixed. What happens to the size of the KV cache? What happens to the number of attention scores?
