# 17 · Multi-head cross-attention with reusable encoder memory
<!-- lib: torch | minutes: 35 | level: 3 -->

A translation decoder has generated two target tokens and has five encoder states for the source sentence. Each target token needs its own weighted summary of the source. Implement the cross-attention layer that computes those summaries. The two sequences can have different lengths and feature widths.

## 1. Implement the forward pass (25 minutes)

The starter defines `MultiHeadCrossAttention(d_model, memory_dim, n_heads)` and four biased linear projections. Implement `forward(query, memory, key_valid=None)`, returning `(output, weights)`.

| Tensor | Shape | Meaning |
|---|---|---|
| `query` | `(B, T, D)` | Decoder states |
| `memory` | `(B, S, M)` | Encoder states |
| `key_valid` | `(B, S)` | Optional boolean mask. True marks a real source token. |
| `output` | `(B, T, D)` | Projected context for each target token |
| `weights` | `(B, H, T, S)` | Attention probabilities for each head |

Project Q from the decoder and K and V from the encoder. Each of the H heads uses a consecutive group of `d = D // H` projected channels. Compute scaled dot products, normalize across visible source tokens, take the weighted sum of V, concatenate heads, and apply the output projection. Use PyTorch tensor operations and the supplied layers. Implement attention yourself.

Every target position may attend to every valid source position. With no mask, every source position is valid. Masked keys get exactly zero weight. If an example contains only padding, return exactly zero weights **and zero final output** for that example, even with a nonzero output bias. Backward must produce finite gradients. Assume finite inputs, positive sequence lengths, and D divisible by H.

**Hand check.** With one head, identity projections, zero biases, and a zero query, suppose the source vectors are `[2, 0]`, `[50, 50]`, and `[0, 4]`. If the middle one is padding, the weights should be `[0.5, 0, 0.5]` and the output should be `[1, 2]`.

Check this part with `python3 mlc.py test 17 -k core`.

## 2. Coding follow-up (10 minutes)

During generation, the encoder states stay fixed while the decoder sends new queries. Add two methods to the same module.

- `project_memory(memory)` returns projected `(keys, values)`, each shaped `(B, H, S, d)`.
- `attend_projected(query, cache, key_valid=None)` returns the same output and weights as the forward pass using those cached tensors. The caller must be able to reuse the same cache for successive queries without changing it or rerunning either encoder projection.

Check the follow-up with `python3 mlc.py test 17 -k cache`. Run `python3 mlc.py test 17` to check both parts together.

## Interview follow-ups

1. **Scaling.** Suppose query and key components are independent, zero-mean, and unit-variance. How does the variance of their dot product depend on d? What happens to softmax as d grows?
2. **Heads and parameters.** Hold D and M fixed and double H. Which weight shapes change? Count all trainable parameters, including the four biases.
3. **Masking.** Why can the decoder see the entire source in ordinary translation? Where does the causal mask belong? What happens if you apply softmax to a row of all negative infinities?
4. **Compute and memory.** Give the time for QKᵀ and the weighted sum of V in terms of B, H, T, S, and d. How many scalars would you store to return the per-head attention weights?
5. **Caching.** For one new target token, which operations disappear with the encoder cache? Which still scale with S? How does this cache differ from the decoder's self-attention cache?
6. **Debugging.** A padding mask shaped `(B, S)` appears to work when B equals T and fails for other sizes. Which axes did broadcasting align? Design a small test that exposes the bug.
