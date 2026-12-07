# T4 · Normalize over allowed keys
<!-- lib: torch | minutes: 12 | level: 1 -->

An attention mask describes which keys each query may use. A boolean comparison can build a whole mask by broadcasting a column of query positions against a row of key positions.

```python
import torch

p = torch.arange(3)
allowed = p[:, None] >= p[None, :]
assert allowed.tolist() == [[True, False, False], [True, True, False], [True, True, True]]
scores = torch.tensor([1., 3., 2.])
masked = scores.masked_fill(~allowed[0], float("-inf"))
assert masked.softmax(dim=-1).tolist() == [1., 0., 0.]
```

**Predict.** If you set a forbidden score to 0 before softmax, can it still receive probability? Try a row in which all the allowed scores are negative.

**Try it.** Implement `attention_probs(scores, allowed)`. The scores have shape `(B, H, T, S)` and the boolean mask has shape `(T, S)`. Each query has at least one allowed key. Return the same shape as the scores. Each row must sum to 1 over its allowed keys, and each forbidden key must receive exactly 0.

**Use it in practice.** Problems [10](/#10), [15](/#15), and [16](/#16) all apply a mask before attention aggregates values.
