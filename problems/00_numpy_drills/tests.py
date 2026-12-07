import time

import numpy as np
from _t import close, finite, shape


def test_l2_normalize(sol):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 4)) * 10
    X[2] = 0.0
    out = sol.l2_normalize(X)
    shape(out, (5, 4), "l2_normalize")
    finite(out, "l2_normalize (zero row must not produce NaN)")
    norms = np.linalg.norm(out, axis=1)
    close(norms[[0, 1, 3, 4]], np.ones(4), "row norms")
    close(out[2], np.zeros(4), "zero row")
    assert np.all(X[2] == 0) and abs(np.linalg.norm(X[0]) - 1) > 1e-3, "do not modify the input in place"


def test_pairwise_sq_dists(sol):
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(6, 3)), rng.normal(size=(4, 3))
    want = np.array([[np.sum((a - b) ** 2) for b in B] for a in A])
    out = sol.pairwise_sq_dists(A, B)
    close(out, want, "pairwise_sq_dists")
    self_d = sol.pairwise_sq_dists(A, A)
    assert np.all(self_d >= -1e-9), "distances must be >= 0 (clip tiny negatives from the expansion trick)"


def test_pairwise_sq_dists_is_vectorized(sol):
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(1000, 16)), rng.normal(size=(1000, 16))
    t0 = time.perf_counter()
    out = sol.pairwise_sq_dists(A, B)
    dt = time.perf_counter() - t0
    shape(out, (1000, 1000), "pairwise_sq_dists")
    assert dt < 2.0, "took %.1fs for 1000x1000 -- should be vectorized (no double Python loop)" % dt


def test_topk_indices(sol):
    scores = np.array([[0.1, 0.9, 0.5, 0.7],
                       [3.0, -1.0, 2.0, 5.0]])
    out = np.asarray(sol.topk_indices(scores, 2))
    shape(out, (2, 2), "topk_indices")
    assert out.tolist() == [[1, 3], [3, 0]], "expected [[1, 3], [3, 0]] (largest first), got %s" % out.tolist()
    rng = np.random.default_rng(3)
    S = rng.normal(size=(7, 50))
    out = np.asarray(sol.topk_indices(S, 5))
    want = np.argsort(-S, axis=1)[:, :5]
    assert np.array_equal(out, want), "random case: top-5 indices (best first) do not match"
    full = np.asarray(sol.topk_indices(S, 50))
    assert np.array_equal(full, np.argsort(-S, axis=1)), "k == M must work too"


def test_one_hot(sol):
    out = sol.one_hot(np.array([2, 0, 1, 2]), 4)
    shape(out, (4, 4), "one_hot")
    close(out, np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float), "one_hot")
    assert np.issubdtype(np.asarray(out).dtype, np.floating), "one_hot should return floats"


def test_masked_mean(sol):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3, 5, 2))
    mask = np.array([[1, 1, 1, 0, 0],
                     [1, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0]])
    out = sol.masked_mean(X, mask)
    shape(out, (3, 2), "masked_mean")
    finite(out, "masked_mean (empty row must not produce NaN)")
    close(out[0], X[0, :3].mean(axis=0), "row 0")
    close(out[1], X[1, 0], "row 1")
    close(out[2], np.zeros(2), "row with empty mask")


def test_pick_per_row(sol):
    P = np.arange(12, dtype=float).reshape(4, 3)
    out = sol.pick_per_row(P, np.array([0, 2, 1, 2]))
    shape(out, (4,), "pick_per_row")
    close(out, np.array([0.0, 5.0, 7.0, 11.0]), "pick_per_row")


def test_standardize(sol):
    rng = np.random.default_rng(5)
    X = rng.normal(loc=3.0, scale=7.0, size=(200, 3))
    X[:, 1] = 4.2  # constant column
    out = sol.standardize(X)
    shape(out, (200, 3), "standardize")
    finite(out, "standardize (constant column must not produce NaN)")
    close(out.mean(axis=0), np.zeros(3), "column means", atol=1e-8)
    close(out.std(axis=0)[[0, 2]], np.ones(2), "column stds")
    close(out[:, 1], np.zeros(200), "constant column")


def test_batch_iter(sol):
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    batches = list(sol.batch_iter(X, y, 4, np.random.default_rng(0)))
    assert [len(b[1]) for b in batches] == [4, 4, 2], "batch sizes should be [4, 4, 2], got %s" % [len(b[1]) for b in batches]
    ys = np.concatenate([b[1] for b in batches])
    assert sorted(ys.tolist()) == list(range(10)), "every sample must appear exactly once per epoch"
    assert ys.tolist() != list(range(10)), "data should be shuffled"
    for xb, yb in batches:
        assert np.array_equal(xb[:, 0], 2 * yb), "X and y must be shuffled with the same permutation"
    again = np.concatenate([b[1] for b in sol.batch_iter(X, y, 4, np.random.default_rng(0))])
    assert np.array_equal(ys, again), "same rng seed should give the same order"
