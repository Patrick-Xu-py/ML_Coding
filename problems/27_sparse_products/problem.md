# 27 · Sparse dot products and matrix multiplication
<!-- lib: python | minutes: 20 | level: 2 -->

A feature vector has millions of coordinates, but very few contribute to its dot product. Implement `SparseVector(dense)` and `dot(other)` in plain Python. Keep only nonzero entries after construction. For a dot product, visit the smaller collection of stored entries. Assume matching vector dimensions.

Then implement `sparse_matmul(A, B)` for rectangular, nonempty numeric lists of shapes (m, k) and (k, n). Return a dense m-by-n list. Index the nonzero entries in B so each nonzero A[i][j] visits only the nonzeros in row j of B. Avoid a dense triple loop.

**Hand check.** [0, 3, 0, -2] dotted with [4, 0, 1, 5] gives -10. A row with no shared nonzero coordinates contributes zero.

**Follow-up.** If the vectors arrive as sorted index-value pairs, compare a two-pointer scan with binary search for every entry of the shorter vector.
