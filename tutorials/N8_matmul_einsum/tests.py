import numpy as np


def _loop(Q, K):
    B, T, D = Q.shape
    S = K.shape[1]
    out = np.zeros((B, T, S))
    for b in range(B):
        for t in range(T):
            for s in range(S):
                out[b, t, s] = float(np.dot(Q[b, t], K[b, s])) / np.sqrt(D)
    return out


def _check(sol, Q, K):
    out = np.asarray(sol.scaled_dot_scores(Q, K))
    want = _loop(Q, K)
    assert out.shape == want.shape, "expected shape %s, got %s" % (want.shape, out.shape)
    np.testing.assert_allclose(out, want, rtol=1e-10, atol=1e-12)


def test_worked_example(sol):
    Q = np.array([[[1., 0.], [0., 2.]]])
    K = np.array([[[3., 4.], [5., 6.], [7., 8.]]])
    out = np.asarray(sol.scaled_dot_scores(Q, K))
    assert out.shape == (1, 2, 3), "expected shape (1, 2, 3), got %s" % (out.shape,)
    np.testing.assert_allclose(out, np.array([[[3., 5., 7.], [8., 12., 16.]]]) / np.sqrt(2.))


def test_different_query_and_key_counts(sol):
    rng = np.random.default_rng(0)
    _check(sol, rng.normal(size=(2, 3, 5)), rng.normal(size=(2, 4, 5)))


def test_all_axes_equal_catches_a_wrong_transpose(sol):
    rng = np.random.default_rng(1)
    _check(sol, rng.normal(size=(3, 3, 3)), rng.normal(size=(3, 3, 3)))


def test_single_query_single_key(sol):
    rng = np.random.default_rng(2)
    _check(sol, rng.normal(size=(2, 1, 4)), rng.normal(size=(2, 1, 4)))
