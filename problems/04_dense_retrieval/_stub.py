"""04 · Dense retrieval: exact top-k search -- see problem.md."""
import numpy as np


class DenseIndex:
    def __init__(self, doc_embs):
        """doc_embs: (N, D) float array, not normalized."""
        raise NotImplementedError

    def search(self, queries, k):
        """queries (Q, D) -> (scores (Q, k'), ids (Q, k')) with k' = min(k, N), best first."""
        raise NotImplementedError
