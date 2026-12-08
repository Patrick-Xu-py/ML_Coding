Use np.where to put negative infinity at invalid entries, then call argmax along the candidate axis.

---

Gather winners with one row index and one column index per query. Use valid.any(axis=1) to flag rows that need the sentinel.
