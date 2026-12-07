# 10 · Scaled dot-product and multi-head self-attention
<!-- lib: torch | minutes: 30 | level: 3 -->

The single most likely thing to be asked to write for an LLM role. Do not use
`nn.MultiheadAttention` or `F.scaled_dot_product_attention`.

## Part 1 — `scaled_dot_product_attention(q, k, v, mask=None)`

- `q` `(..., Tq, d)`, `k` `(..., Tk, d)`, `v` `(..., Tk, dv)` — any number of leading dims
- `mask`: bool, broadcastable to `(..., Tq, Tk)`, **`True` = this query may attend to this key**
- returns `(output, attn)`: `output` `(..., Tq, dv)`, `attn` `(..., Tq, Tk)` (rows sum to 1,
  exactly 0 on masked positions)

`attn = softmax(q kᵀ / sqrt(d))`

## Part 2 — `MultiHeadSelfAttention(d_model, n_heads)`

`__init__` is given (four `nn.Linear` layers: `q_proj`, `k_proj`, `v_proj`, `out_proj` — keep
the names, the tests copy your weights into a reference module). Implement

`forward(x, mask=None)` → `(B, T, d_model)`

- `x` is `(B, T, d_model)`
- `mask` is bool, `True` = may attend, of shape `(T, T)` (same for the whole batch, e.g. a causal
  mask) **or** `(B, T, T)` (per example, e.g. padding). It must apply to every head.
- split into `n_heads` heads of size `d_model // n_heads`, attend per head, concatenate, `out_proj`

## Follow-ups to be ready for
- Why divide by `sqrt(d)`?
- Time and memory complexity in `T`. What do FlashAttention / sparse / linear attention change?
- Why multiple heads instead of one big one? Parameter count vs single-head?
- How does a KV cache change `forward` at inference time?
- How do you combine a causal mask with a padding mask?
- Where does position information come from? (absolute, RoPE, ALiBi)
