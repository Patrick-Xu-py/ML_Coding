# N7 · Regroup axes with reshape and transpose
<!-- lib: numpy | minutes: 12 | level: 1 | skill: Reshaping and axes -->

`reshape` never moves data. It reads the elements in row-major order (last axis fastest) and cuts that one long sequence into new groups. `transpose` is what changes the order. Two arrays can have the same shape and different contents depending on which one you used.

```python
import numpy as np

x = np.arange(6)
a = x.reshape(2, 3)
assert a.tolist() == [[0, 1, 2], [3, 4, 5]]
assert a.T.tolist() == [[0, 3], [1, 4], [2, 5]]
assert x.reshape(3, 2).tolist() == [[0, 1], [2, 3], [4, 5]]
assert a.reshape(-1).tolist() == [0, 1, 2, 3, 4, 5]
```

`a.T` and `x.reshape(3, 2)` are both `(3, 2)`. Only the transpose turned rows into columns. A `-1` asks NumPy to work out that one length.

The usual recipe has three steps: reshape to split an axis into two, transpose to bring the axes you want next to each other, reshape to merge them.

**Predict.** For a `(4, 4)` image, `img.reshape(2, 2, 2, 2)` has axes (patch row, row inside the patch, patch column, column inside the patch). Which two axes must swap so that the four pixels of each 2 x 2 patch are adjacent? What would `img.reshape(4, 4)` with no transpose give you instead of patches?

**Try it.** Implement `to_patches(img, p)` for an array shaped `(H, W)` where `p` divides both H and W. Return an array shaped `(H // p * W // p, p * p)`. Patches are listed left to right, then top to bottom, and the pixels inside a patch follow the same order. Use reshape and transpose only.

**Follow-up.** Does the result share memory with `img`? Which of the three steps forces a copy?

Practice next with head splitting in PyTorch lesson T5 and attention in [problem 10](/#10).
