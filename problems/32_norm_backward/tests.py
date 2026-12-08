import numpy as np
from _t import numeric_grad


def test_affine_forward_and_constant_rows(sol):
    x = np.array([[1., 3.], [5., 5.]])
    g, b = np.array([2., .5]), np.array([1., -3.])
    out, _ = sol.layernorm_forward(x, g, b, eps=1)
    np.testing.assert_allclose(out, [[1-2/np.sqrt(2), -3+.5/np.sqrt(2)], b])


def test_all_three_gradients(sol):
    rng = np.random.default_rng(32)
    x, g, b, upstream = (rng.normal(size=s) for s in ((3, 4), 4, 4, (3, 4)))
    def loss():
        out, _ = sol.layernorm_forward(x, g, b, eps=.03)
        return (out * upstream).sum()
    _, cache = sol.layernorm_forward(x, g, b, eps=.03)
    grads = sol.layernorm_backward(upstream, cache)
    assert len(grads) == 3
    for analytic, p in zip(grads, (x, g, b)):
        assert analytic.shape == p.shape
        np.testing.assert_allclose(analytic, numeric_grad(loss, p), rtol=1e-6, atol=1e-8)


def test_rmsnorm_preserves_constant_signal(sol):
    x = np.array([[0., 0.], [-3., -3.], [0., 4.]])
    w = np.array([2., .5])
    want = np.array([x[0], x[1] * w / np.sqrt(10), x[2] * w / 3])
    np.testing.assert_allclose(sol.rmsnorm(x, w, eps=1), want)
