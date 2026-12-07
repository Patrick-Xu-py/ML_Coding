# 05 · Ranking metrics
<!-- lib: python | minutes: 25 | level: 2 -->

A search team will expect you to write these without looking anything up. Plain Python
(`math` is enough). Ranks are **1-based** in all formulas; `ranked` is a list of doc ids,
best first, without duplicates.

1. `recall_at_k(ranked, relevant, k)` — fraction of the relevant set found in the top `k`.
   `relevant` is a set of ids. Returns `0.0` if `relevant` is empty.
2. `mrr(ranked_lists, relevant_sets)` — mean reciprocal rank over queries: for each query
   `1 / rank` of the **first** relevant doc, `0` if none is retrieved.
3. `average_precision(ranked, relevant)` — mean of `precision@i` over the positions `i`
   that hold a relevant doc, divided by `len(relevant)` (so missing relevant docs count as 0).
   Returns `0.0` if `relevant` is empty.
4. `dcg_at_k(gains, k)` — `gains` are graded relevance labels in ranked order:

   `DCG@k = Σ_{i=1..k} (2^gain_i − 1) / log2(i + 1)`
5. `ndcg_at_k(ranked, relevance, k)` — `relevance` is a dict `doc_id → grade` (missing = 0).
   `NDCG@k = DCG@k / IDCG@k`, where the ideal ranking sorts **all** judged docs by grade.
   Returns `0.0` if `IDCG@k == 0`.

## Example

```python
ranked, relevant = ["d3", "d1", "d7", "d2", "d5"], {"d1", "d2", "d9"}
recall_at_k(ranked, relevant, 2)      # 1/3
average_precision(ranked, relevant)   # (1/2 + 2/4) / 3 = 1/3
```

## Follow-ups to be ready for
- When would you look at MRR vs NDCG vs recall@k? Which one for first-stage retrieval, which for the reranker?
- Why the log discount? Why `2^g − 1` rather than `g`?
- NDCG is not differentiable: how do you train a ranker for it? (pairwise / listwise losses, LambdaRank)
- Offline NDCG went up, online metrics did not. What could be going on?
