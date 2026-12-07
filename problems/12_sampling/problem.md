# 12 · Decoding: temperature, top-k, top-p, generate
<!-- lib: torch | minutes: 30 | level: 2 -->

Implement the sampling side of an LLM.

1. `top_k_filter(logits, k)` — `logits` `(..., V)`. Return a **new** tensor where everything
   except the `k` largest logits of each row is `-inf`. `k >= V` leaves the logits unchanged.
2. `top_p_filter(logits, p)` — nucleus filtering. In each row keep the **smallest** set of
   highest-probability tokens whose total probability is at least `p`; set the rest to `-inf`.
   The most likely token is always kept.
3. `sample_next(logits, temperature=1.0, top_k=None, top_p=None, generator=None)` —
   `logits` `(B, V)` → `(B,)` long tensor of sampled token ids.
   - `temperature == 0` means greedy: return the argmax (ignore `top_k` / `top_p`)
   - otherwise apply, in this order: temperature → top-k → top-p → sample from the softmax
   - pass `generator` on to `torch.multinomial` so that the tests are reproducible
4. `generate(model, idx, max_new_tokens, **sampling_kwargs)` — autoregressive loop.
   `model(idx)` returns logits `(B, T, V)` for an input `(B, T)`; append one sampled token per
   step and return `(B, T + max_new_tokens)`. Run it under `torch.no_grad()`.

## Example

```python
probs = [0.5, 0.3, 0.15, 0.05]
top_p_filter(log(probs), 0.75)   # keeps the first two tokens (0.5 + 0.3 >= 0.75)
top_p_filter(log(probs), 0.85)   # keeps the first three
```

## Follow-ups to be ready for
- What does temperature do to the entropy of the distribution?
- Top-k vs top-p: when does each one misbehave?
- Why is `generate` O(T²) per sequence as written, and how does a KV cache fix it?
- Beam search: sketch it. Why is it rarely used for open-ended generation?
- How would you stop at EOS when the sequences in a batch finish at different times?
