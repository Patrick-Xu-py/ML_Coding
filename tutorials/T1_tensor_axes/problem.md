# T1 · Read a batch of token IDs
<!-- lib: torch | minutes: 8 | level: 1 -->

A language model receives many sequences at once. In a tensor of shape `(B, T)`, row `b` is one example and column `t` is one position. Token IDs are integers. Use `torch.long` when turning token IDs into a tensor for an embedding.

```python
import torch

ids = torch.tensor([[4, 9, 2], [7, 3, 8]], dtype=torch.long)
assert ids.shape == (2, 3)
assert ids[1].tolist() == [7, 3, 8]
assert ids[:, 0].tolist() == [4, 7]
assert ids[:, :1].shape == (2, 1)
```

**Predict.** What does `ids[:, 1:]` contain? Trace row 0 and row 1 separately. A slice keeps the time axis even when only one column remains.

**Try it.** Implement `next_token_pairs(ids)`. For each sequence, build the model inputs and the next-token targets. The first row above should give inputs `[4, 9]` and targets `[9, 2]`. Return two tensors of shape `(B, T-1)`. With just one token there are zero pairs.

**Use it in practice.** Problem [13](/#13) trains Mini GPT on aligned inputs and targets.
