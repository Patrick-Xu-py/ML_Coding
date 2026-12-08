Write the shapes: you have `(B, T, D)` and `(B, S, D)` and want `(B, T, S)`. Which operand needs its last two axes swapped before `@`?

---

Use `np.swapaxes(K, -1, -2)` or `K.transpose(0, 2, 1)`, multiply with `@`, then divide by `np.sqrt(D)` where D is `Q.shape[-1]`. `np.einsum("btd,bsd->bts", Q, K)` gives the same product.
