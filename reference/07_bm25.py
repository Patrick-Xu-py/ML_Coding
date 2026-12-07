"""Reference solution: 07 · BM25 with an inverted index."""
import heapq
import math
from collections import Counter, defaultdict


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / self.N if self.N else 0.0
        self.postings = defaultdict(dict)                 # term -> {doc_id: tf}
        for d, doc in enumerate(corpus):
            for t, tf in Counter(doc).items():
                self.postings[t][d] = tf

    def idf(self, term):
        df = len(self.postings.get(term, ()))
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def _term_score(self, idf, tf, d):
        norm = self.k1 * (1.0 - self.b + self.b * self.doc_len[d] / self.avgdl)   # length normalization
        return idf * tf * (self.k1 + 1.0) / (tf + norm)

    def score(self, query_tokens, doc_id):
        total = 0.0
        for t in set(query_tokens):
            tf = self.postings.get(t, {}).get(doc_id, 0)
            if tf:
                total += self._term_score(self.idf(t), tf, doc_id)
        return total

    def search(self, query_tokens, k=10):
        scores = defaultdict(float)
        for t in set(query_tokens):                       # term-at-a-time over the postings only
            posting = self.postings.get(t)
            if not posting:
                continue
            idf = self.idf(t)
            for d, tf in posting.items():
                scores[d] += self._term_score(idf, tf, d)
        return heapq.nsmallest(k, scores.items(), key=lambda x: (-x[1], x[0]))   # O(M log k)
