"""07 · BM25 with an inverted index -- see problem.md."""
import math
from collections import Counter, defaultdict


class BM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        """corpus: list of documents, each a list of string tokens. Build the index here."""
        raise NotImplementedError

    def idf(self, term):
        """ln(1 + (N - df + 0.5) / (df + 0.5)); 0.0 for a term that is not in the corpus."""
        raise NotImplementedError

    def score(self, query_tokens, doc_id):
        """BM25 score of one document for the query (query = set of terms)."""
        raise NotImplementedError

    def search(self, query_tokens, k=10):
        """-> list of (doc_id, score), best first, ties by smaller doc_id, only matching docs."""
        raise NotImplementedError
