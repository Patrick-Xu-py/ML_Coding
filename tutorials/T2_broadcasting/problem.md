# T2 · Reduce and broadcast along an axis
<!-- lib: torch | minutes: 10 | level: 1 -->

PyTorch aligns dimensions from the right. Two dimensions can broadcast when their sizes match or one size is 1. Use `keepdim=True` to remember which axis a reduction summarized.

```python
import torch

scores = torch.tensor([[2., 5., 8.], [10., 11., 12.]])
peak = scores.amax(dim=1, keepdim=True)
assert peak.tolist() == [[8.], [12.]]
assert (scores - peak).tolist() == [[-6., -3., 0.], [-2., -1., 0.]]
```

**Predict.** If you omit `keepdim=True`, the peaks have shape `(2,)`. Which dimension of `(2, 3)` would PyTorch try to match against that 2?

**Try it.** Implement `center_tokens(x)` for floating-point features shaped `(B, T, D)`. For each example and feature, subtract its mean over the tokens. For the single example `[[1., 10.], [3., 16.]]`, the two centered tokens should be `[-1., -3.]` and `[1., 3.]`. Return the original shape and preserve the input for other callers.

**Use it in practice.** In problems [09](/#09) and [14](/#14), singleton dimensions let a mask or an angle apply to many features or heads.
