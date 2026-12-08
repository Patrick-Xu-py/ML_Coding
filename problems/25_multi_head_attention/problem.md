# 25 · Multi-head attention from scratch
<!-- lib: torch | minutes: 30 | level: 3 -->

Write the original Transformer's multi-head attention layer, starting with an empty `nn.Module`. The same module should support self-attention, where the three inputs are the same tensor, and encoder–decoder attention, where the query sequence can be shorter than the key/value sequence.

```python
layer = MultiHeadAttention(d_model=64, n_heads=8)
output, weights = layer(query, key, value, mask=None)
```

## Contract

- Inputs are batch-first. `query` has shape `(B, Tq, D)`. Both `key` and `value` have shape `(B, Tk, D)`, where `D = d_model`. Let `H = n_heads` and `d = D // H`. Raise `ValueError` if the positive dimensions D and H are incompatible.
- In the constructor, create four independent, trainable, **bias-free** linear projections from D to D. Name them `q_proj`, `k_proj`, `v_proj`, and `out_proj` so the grader can load known weights.
- Each head uses its own consecutive block of d projected features. Compute scaled dot-product attention for every head, concatenate the head outputs in head order, and apply the output projection. Return `output` of shape `(B, Tq, D)` and per-head probabilities `weights` of shape `(B, H, Tq, Tk)`.
- The optional boolean `mask` is either shared across the batch, `(Tq, Tk)`, or per example, `(B, Tq, Tk)`. True means a query may attend to that key. Every query has at least one visible key. Masked weights must be zero and each row must sum to one.

Use `nn.Linear` and basic tensor operations. Implement the attention calculation yourself and process all heads together. The exercise covers the attention sublayer alone, with dropout disabled.

## Check by hand

Set `D=2`, `H=2`, and all four projections to the identity. Use one query:

```text
query = [[ln(3), ln(3)]]
key   = [[1, -1], [0, 0]]
value = [[2,  4], [6, 8]]
```

Head 0 assigns probabilities `[3/4, 1/4]`. Head 1 assigns `[1/4, 3/4]`. The concatenated output for the query is `[3, 7]`. With a mask that allows only the second key, the output becomes `[6, 8]`.

## Interview follow-ups

1. Why does the scale use the width of one head? What would happen to the logits if you divided by the square root of the full model width instead?
2. Hold D fixed and double H. How do the parameter count and the number of stored attention probabilities change?
3. For self-attention, how could you compute Q, K, and V with one linear call? Which inputs can share a projection call in encoder–decoder attention?
