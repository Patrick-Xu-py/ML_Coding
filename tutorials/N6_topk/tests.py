import numpy as np


def _check(sol, scores, k):
    idx, vals = sol.topk(scores, k)
    idx, vals = np.asarray(idx), np.asarray(vals)
    want_idx = np.argsort(-scores, axis=1)[:, :k]
    assert idx.shape == want_idx.shape, "idx: expected shape %s, got %s" % (want_idx.shape, idx.shape)
    assert vals.shape == want_idx.shape, "vals: expected shape %s, got %s" % (want_idx.shape, vals.shape)
    assert np.issubdtype(idx.dtype, np.integer), "idx should hold integer column indices, got dtype %s" % idx.dtype
    assert np.array_equal(idx, want_idx), "indices are not the k largest per row in best-first order"
    np.testing.assert_allclose(vals, np.take_along_axis(scores, want_idx, axis=1))


def test_worked_example(sol):
    scores = np.array([[0.1, 0.9, 0.5, 0.7], [3.0, -1.0, 2.0, 5.0]])
    before = scores.copy()
    idx, vals = sol.topk(scores, 2)
    assert np.asarray(idx).tolist() == [[1, 3], [3, 0]]
    assert np.asarray(vals).tolist() == [[0.9, 0.7], [5.0, 3.0]]
    assert np.array_equal(scores, before), "do not modify the input"


def test_random_rows_are_ordered_best_first(sol):
    rng = np.random.default_rng(0)
    _check(sol, rng.normal(size=(7, 50)), 5)


def test_k_equals_m_and_k_equals_one(sol):
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(4, 6))
    _check(sol, scores, 6)
    _check(sol, scores, 1)


def test_single_row_keeps_both_axes(sol):
    _check(sol, np.array([[2.0, -1.0, 9.0]]), 2)
