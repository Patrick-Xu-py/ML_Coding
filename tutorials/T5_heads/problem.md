# T5 · Split heads and multiply batches of matrices
<!-- lib: torch | minutes: 12 | level: 1 -->

An attention projection often produces `(B, T, H*D)`. Splitting the last dimension recovers head and channel axes. Moving the head axis before time then gives each head its own matrix of token vectors.

```python
import torch

x = torch.arange(12.).reshape(1, 3, 4)
heads = x.reshape(1, 3, 2, 2).transpose(1, 2)
assert heads.shape == (1, 2, 3, 2)
assert heads[0, 1, 0].tolist() == [2., 3.]
```

Matrix multiplication acts on the last two axes. For one head, a query matrix `(T, D)` times a transposed key matrix `(D, S)` yields one dot product for each of the `T × S` query-key pairs.

**Try it.** Implement `head_scores(q, k, n_heads)`. The inputs have shapes `(B, T, H*D)` and `(B, S, H*D)` with `H = n_heads`. Return the raw dot products shaped `(B, H, T, S)`. Each head uses its own consecutive block of D channels. Leave scaling, masking, and softmax for the attention problems.

**Use it in practice.** Problem [10](/#10) adds scaling and value aggregation. Problem [15](/#15) changes which keys each query head uses.
