Build everything once in `__init__`; afterwards it is all lookups:

- `self.doc_len[d]`, `self.avgdl`, `self.N`
- the inverted index `self.postings: dict[str, dict[int, int]]`, i.e. term → {doc_id: tf}
  `for d, doc in enumerate(corpus): for t, tf in Counter(doc).items(): postings[t][d] = tf`
- `df(t) = len(self.postings[t])`

---

`score(query, d)`: `for t in set(query)`, read `tf = posting.get(d, 0)` from `self.postings.get(t, {})`; skip when it is 0, otherwise apply the formula. Compute `k1 * (1 - b + b * dl / avgdl)` once — it depends only on the document.

---

`search`: accumulate **term-at-a-time**, touching only the postings of the query terms:

```
scores = defaultdict(float)
for t in set(query):
    posting = self.postings.get(t)
    if not posting: continue
    idf = self.idf(t)
    for d, tf in posting.items():
        norm = self.k1 * (1 - self.b + self.b * self.doc_len[d] / self.avgdl)
        scores[d] += idf * tf * (self.k1 + 1) / (tf + norm)
return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
```

The follow-up "top-k without a full sort": `heapq.nsmallest(k, scores.items(), key=lambda x: (-x[1], x[0]))`, O(M log k).
