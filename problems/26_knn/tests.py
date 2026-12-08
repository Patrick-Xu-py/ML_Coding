import numpy as np


def test_neighbor_and_vote_ties(sol):
    x = np.array([[0.], [2.], [4.]])
    y = np.array([9, 3, 9])
    q = np.array([[1.]])
    np.testing.assert_array_equal(sol.knn_predict(x, y, q, 1), [9])
    np.testing.assert_array_equal(sol.knn_predict(x, y, q, 2), [3])


def test_batched_predictions(sol):
    rng = np.random.default_rng(26)
    x, q = rng.normal(size=(17, 3)), rng.normal(size=(5, 3))
    y = rng.choice([-40, 9, 83], len(x))
    for k in (1, 4, len(x)):
        want = []
        for point in q:
            idx = np.argsort(np.linalg.norm(x - point, axis=1), kind="stable")[:k]
            want.append(min(y[idx], key=lambda label: (-sum(y[idx] == label), label)))
        np.testing.assert_array_equal(sol.knn_predict(x, y, q, k), want)


def test_no_queries(sol):
    pred = sol.knn_predict(np.ones((2, 3)), np.array([1, 2]), np.empty((0, 3)), 2)
    assert pred.shape == (0,)
