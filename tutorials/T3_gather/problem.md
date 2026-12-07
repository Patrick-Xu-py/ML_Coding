# T3 · Select a different index for each token
<!-- lib: torch | minutes: 10 | level: 1 -->

A classifier produces one score per class. Each example can have a different target class. `gather(dim, index)` takes values along one axis and gives the result the same shape as the integer index tensor.

```python
import torch

scores = torch.tensor([[1., 4., 2.], [8., 5., 7.]])
choices = torch.tensor([1, 0])
columns = choices.unsqueeze(-1)
assert columns.shape == (2, 1)
assert scores.gather(1, columns).tolist() == [[4.], [8.]]
```

**Predict.** What happens if the second choice changes from 0 to 2? Only one selected value should change.

**Try it.** Implement `token_scores(scores, ids)`. For scores shaped `(B, T, V)` and valid class indices shaped `(B, T)`, return one raw score per token, shaped `(B, T)`. Keep the batch and time axes even when their sizes are 1. Use a single gather.

**Use it in practice.** Problem [09](/#09) applies this lookup to log-probabilities. Problem [12](/#12) uses per-row token indices during sampling.
