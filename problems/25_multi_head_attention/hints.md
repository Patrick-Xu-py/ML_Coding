Start with a single head. A query matrix with Tq rows times a transposed key matrix with Tk columns gives one score for every query-key pair. Which dimension should softmax sum over?

---

A projected sequence starts with shape (B, T, D). Split the feature axis into (H, d), then move the head axis before the token axis. Use each input's own sequence length when reshaping.

---

Scale scores by 1/sqrt(d) and mask forbidden entries before softmax. A per-example mask needs a singleton head axis. After mixing the values, transpose back to (B, Tq, H, d) before merging H and d. A reshape after that transpose can handle noncontiguous storage.
