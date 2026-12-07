import numpy as np
from _t import close, shape


def _blobs(seed=0, n_per=60):
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    X = np.concatenate([rng.normal(size=(n_per, 2)) + m for m in means])
    y = np.repeat(np.arange(3), n_per)
    perm = rng.permutation(len(X))
    return X[perm], y[perm], means


def test_assign(sol):
    X = np.array([[0.0, 0.0], [1.0, 0.0], [9.0, 9.0], [10.0, 10.0], [4.0, 4.0]])
    C = np.array([[0.0, 0.0], [10.0, 10.0]])
    labels = np.asarray(sol.assign(X, C))
    shape(labels, (5,), "labels")
    assert labels.tolist() == [0, 0, 1, 1, 0], "expected [0, 0, 1, 1, 0], got %s" % labels.tolist()
    assert np.issubdtype(labels.dtype, np.integer), "labels should be integers"


def test_assign_random(sol):
    rng = np.random.default_rng(1)
    X, C = rng.normal(size=(200, 5)), rng.normal(size=(7, 5))
    want = np.array([np.argmin([np.sum((x - c) ** 2) for c in C]) for x in X])
    assert np.array_equal(np.asarray(sol.assign(X, C)), want), "nearest-centroid assignment differs from brute force"


def test_update(sol):
    X = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
    old = np.array([[5.0, 5.0], [6.0, 6.0]])
    new = sol.update(X, np.array([0, 0, 1]), old)
    close(new, np.array([[1.0, 0.0], [10.0, 10.0]]), "centroids")


def test_update_empty_cluster(sol):
    X = np.array([[0.0, 0.0], [2.0, 0.0], [10.0, 10.0]])
    old = np.array([[5.0, 5.0], [6.0, 6.0], [-3.0, 7.0]])
    new = sol.update(X, np.array([0, 0, 1]), old)
    shape(new, (3, 2), "centroids")
    assert np.all(np.isfinite(np.asarray(new))), "empty cluster produced NaN (mean of zero points)"
    close(new[2], old[2], "empty cluster should keep its old centroid")
    close(old, np.array([[5.0, 5.0], [6.0, 6.0], [-3.0, 7.0]]), "do not modify the centroids argument in place")


def test_kmeans_recovers_blobs(sol):
    X, y, means = _blobs()
    init = np.array([[1.0, 1.0], [8.0, 1.0], [1.0, 8.0]])
    keep = init.copy()
    C, labels = sol.kmeans(X, 3, init=init)
    close(init, keep, "do not modify init in place")
    shape(C, (3, 2), "centroids")
    shape(np.asarray(labels), (len(X),), "labels")
    assert np.array_equal(np.asarray(labels), y), "with this init, cluster i should be exactly blob i"
    close(C, np.stack([X[y == j].mean(axis=0) for j in range(3)]), "centroids = blob means", atol=1e-6)


def test_kmeans_bad_init_still_converges(sol):
    X, y, _ = _blobs(seed=1)
    init = np.array([[20.0, 20.0], [21.0, 20.0], [20.0, 21.0]])   # all far away, clusters go empty at first
    C, labels = sol.kmeans(X, 3, init=init)
    assert np.all(np.isfinite(np.asarray(C))), "centroids contain NaN -- empty clusters?"
    assert np.array_equal(np.asarray(labels), np.asarray(sol.assign(X, C))), "returned labels are not the nearest returned centroid"


def test_kmeans_random_init(sol):
    X, _, _ = _blobs(seed=2)
    C1, l1 = sol.kmeans(X, 3, seed=7)
    C2, l2 = sol.kmeans(X, 3, seed=7)
    shape(C1, (3, 2), "centroids")
    close(C1, C2, "same seed must give the same result")
    assert np.array_equal(np.asarray(l1), np.asarray(sol.assign(X, C1))), "returned labels are not consistent with returned centroids"
    C0, _ = sol.kmeans(X, 3, n_iters=0, seed=3)
    C0 = np.asarray(C0)
    for c in C0:
        assert np.any(np.all(np.isclose(X, c), axis=1)), "with n_iters=0 the centroids should be the initial ones, i.e. actual data points"
    assert len(np.unique(C0, axis=0)) == 3, "initial centroids must be distinct points (sample without replacement)"


def test_kmeans_k_equals_n(sol):
    X = np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 1.0], [-4.0, 3.0]])
    C, labels = sol.kmeans(X, 4, seed=0)
    assert sorted(np.asarray(labels).tolist()) == [0, 1, 2, 3], "with k == N every point is its own cluster"
    close(np.asarray(C)[np.asarray(labels)], X, "each point's centroid is the point itself")
