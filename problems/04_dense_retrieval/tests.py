import time

import numpy as np
from _t import close, finite, shape


def _brute(docs, queries, k):
    dn = docs / np.maximum(np.linalg.norm(docs, axis=1, keepdims=True), 1e-12)
    qn = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-12)
    S = qn @ dn.T
    ids = np.argsort(-S, axis=1)[:, :k]
    return np.take_along_axis(S, ids, axis=1), ids


def test_tiny_example(sol):
    docs = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0], [-1.0, 0.0]])
    scores, ids = sol.DenseIndex(docs).search(np.array([[5.0, 0.0]]), 2)
    shape(np.asarray(ids), (1, 2), "ids")
    shape(np.asarray(scores), (1, 2), "scores")
    assert np.asarray(ids).tolist() == [[0, 2]], "expected ids [[0, 2]], got %s" % np.asarray(ids).tolist()
    close(scores, np.array([[1.0, 0.70710678]]), "scores (cosine, so vector lengths must not matter)")


def test_matches_brute_force(sol):
    rng = np.random.default_rng(0)
    docs = rng.normal(size=(500, 16)) * rng.uniform(0.1, 10, size=(500, 1))   # very different norms
    queries = rng.normal(size=(20, 16)) * 3
    scores, ids = sol.DenseIndex(docs).search(queries, 10)
    want_s, want_i = _brute(docs, queries, 10)
    assert np.array_equal(np.asarray(ids), want_i), "ids differ from brute force (norms of docs vary a lot -- cosine, not dot product)"
    close(scores, want_s, "scores")
    assert np.all(np.diff(np.asarray(scores), axis=1) <= 1e-12), "each row of scores must be sorted descending"


def test_k_edge_cases(sol):
    rng = np.random.default_rng(1)
    docs, queries = rng.normal(size=(6, 4)), rng.normal(size=(3, 4))
    index = sol.DenseIndex(docs)
    s, i = index.search(queries, 6)
    assert np.array_equal(np.asarray(i), _brute(docs, queries, 6)[1]), "k == N should return all docs in order"
    s, i = index.search(queries, 50)
    shape(np.asarray(i), (3, 6), "ids when k > N")
    s, i = index.search(queries, 1)
    shape(np.asarray(i), (3, 1), "ids when k == 1")
    assert np.array_equal(np.asarray(i), _brute(docs, queries, 1)[1]), "k == 1 result is wrong"


def test_zero_vector_doc(sol):
    docs = np.array([[1.0, 0.0], [0.0, 0.0], [-1.0, 0.0]])
    scores, ids = sol.DenseIndex(docs).search(np.array([[2.0, 0.0]]), 3)
    finite(scores, "scores with an all-zero document")
    assert np.asarray(ids).tolist() == [[0, 1, 2]], "zero vector has similarity 0: expected order [[0, 1, 2]], got %s" % np.asarray(ids).tolist()


def test_does_not_modify_inputs(sol):
    rng = np.random.default_rng(2)
    docs, queries = rng.normal(size=(30, 8)) * 4, rng.normal(size=(5, 8)) * 4
    d0, q0 = docs.copy(), queries.copy()
    sol.DenseIndex(docs).search(queries, 3)
    assert np.array_equal(docs, d0) and np.array_equal(queries, q0), "inputs were modified in place"


def test_speed(sol):
    rng = np.random.default_rng(3)
    docs, queries = rng.normal(size=(20000, 64)).astype(np.float32), rng.normal(size=(200, 64)).astype(np.float32)
    index = sol.DenseIndex(docs)
    t0 = time.perf_counter()
    scores, ids = index.search(queries, 10)
    dt = time.perf_counter() - t0
    shape(np.asarray(ids), (200, 10), "ids")
    assert dt < 3.0, "200 queries x 20k docs took %.1fs -- should be one matrix product + argpartition" % dt
