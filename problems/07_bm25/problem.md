# 07 · BM25 with an inverted index
<!-- lib: python | minutes: 30 | level: 2 -->

Implement the lexical baseline every search system is compared with. Plain Python.

```python
bm25 = BM25(corpus, k1=1.5, b=0.75)   # corpus: list of documents, each a list of tokens
bm25.score(query_tokens, doc_id)       # float
bm25.search(query_tokens, k)           # [(doc_id, score), ...] best first
```

Scoring (the Lucene / Elasticsearch variant, whose IDF is never negative):

```
idf(t)      = ln( 1 + (N − df(t) + 0.5) / (df(t) + 0.5) )
score(q, d) = Σ_{t ∈ set(q)}  idf(t) · tf(t, d) · (k1 + 1)
                              ─────────────────────────────────────────
                              tf(t, d) + k1 · (1 − b + b · |d| / avgdl)
```

- `N` = number of documents, `df(t)` = number of documents containing `t`,
  `tf(t, d)` = count of `t` in `d`, `|d|` = length of `d` in tokens, `avgdl` = mean length
- a query is treated as a **set** of terms (duplicates in the query do not count twice)
- terms that are not in the corpus contribute 0
- `search` returns at most `k` documents, only documents with **at least one matching term**,
  sorted by score descending, ties broken by smaller `doc_id`
- `search` must use an **inverted index** (`term → postings`); it must not score every document

## Follow-ups to be ready for
- What do `k1` and `b` control? What happens at `b = 0`, at `k1 = 0`?
- Why does term frequency saturate? Compare with TF-IDF.
- How do you get the top-k without sorting all candidates? (heap; WAND / MaxScore for early termination)
- How would you combine BM25 with a dense retriever? (score fusion, reciprocal rank fusion, rerank)
- Where does BM25 beat dense retrieval, and where does it lose?
