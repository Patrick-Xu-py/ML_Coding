There is no algorithmic difficulty here; what is tested is whether your definitions are exact and your edge cases handled. One by one:

- recall@k: the denominator is `len(relevant)`, not k (that would be precision@k).
- MRR: only the **first** relevant document counts; `enumerate(ranked, start=1)` gives 1-based ranks.
- AP: walk down the ranked list keeping a running `hits`; at each relevant document add `hits / rank`; divide by `len(relevant)` at the end.

---

DCG: `sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gains[:k], start=1))`.
Note `log2(i + 1)`: the discount at rank 1 is log2(2) = 1.

---

NDCG:
- actual gains: `[relevance.get(d, 0) for d in ranked]`
- ideal gains: `sorted(relevance.values(), reverse=True)` — from **all** judged documents, not only the retrieved ones. Computing IDCG by re-sorting your own results is the most common mistake; it flatters a system that missed relevant documents.
- return 0.0 when `idcg == 0`.
