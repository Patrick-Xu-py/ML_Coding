Compute the row maximum with `keepdims=True`, subtract it, and only then call `np.exp`. Every reduction in this function is over `axis=1`.

---

The log-sum-exp of a row is `m + np.log(np.exp(scores - m).sum(axis=1, keepdims=True))`. Subtract it from `scores`. Do not compute the softmax and take its log.
