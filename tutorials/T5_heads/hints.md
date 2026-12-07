Give q and k separate token lengths when reshaping. T and S may differ.

---

With both inputs in (batch, head, token, channel) order, transpose the last two axes of k before multiplying.
