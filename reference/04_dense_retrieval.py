"""Reference solution: 04 · Dense retrieval: exact top-k search."""
import numpy as np


def _normalize(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


class DenseIndex:
    def __init__(self, doc_embs):
        self.docs = _normalize(np.asarray(doc_embs))          # (N, D), normalized once at build time

    def search(self, queries, k):
        q = _normalize(np.asarray(queries))                    # (Q, D)
        S = q @ self.docs.T                                    # (Q, N) cosine similarities
        k = min(k, S.shape[1])
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]       # O(N): top-k, unordered
        part_scores = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-part_scores, axis=1)               # O(k log k): order just the k winners
        ids = np.take_along_axis(part, order, axis=1)
        scores = np.take_along_axis(part_scores, order, axis=1)
        return scores, ids
