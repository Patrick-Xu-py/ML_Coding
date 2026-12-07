# 04 · Dense retrieval: exact top-k search
<!-- lib: numpy | minutes: 20 | level: 2 -->

You have `N` document embeddings. Build the brute-force index that every ANN index
is measured against: batched **cosine-similarity top-k**.

```python
index = DenseIndex(doc_embs)            # doc_embs: (N, D) float array, NOT normalized
scores, ids = index.search(queries, k)   # queries: (Q, D), NOT normalized
```

- `scores` is `(Q, k)` cosine similarities, each row sorted **descending**
- `ids` is `(Q, k)` integer document ids in the same order
- if `k > N`, return `N` results per query
- an all-zero document vector has similarity 0 with everything (no NaN)
- no Python loop over queries or documents
- normalize documents **once** at build time, not on every search

## Follow-ups to be ready for
- Complexity of one search. Why `argpartition` rather than a full `argsort`?
- `N = 100M`, `D = 768`: how much memory? What do you do? (IVF, HNSW, PQ, sharding)
- Cosine vs dot product vs L2: when are the rankings identical?
- How do you evaluate an ANN index against this one? (recall@k vs latency)
- The query batch is huge and `Q × N` does not fit in memory: what changes?
