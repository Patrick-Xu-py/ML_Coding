import numpy as np
from _t import close, finite, numeric_grad, shape


def test_softmax_basic(sol):
    out = sol.softmax(np.array([1.0, 2.0, 3.0]))
    close(out, np.array([0.09003057, 0.24472847, 0.66524096]), "softmax([1,2,3])")
    X = np.random.default_rng(0).normal(size=(4, 5))
    out = sol.softmax(X)
    shape(out, (4, 5), "softmax")
    close(out.sum(axis=-1), np.ones(4), "row sums")


def test_softmax_axis(sol):
    X = np.random.default_rng(1).normal(size=(2, 3, 4))
    close(sol.softmax(X, axis=1).sum(axis=1), np.ones((2, 4)), "sums along axis=1")
    close(sol.softmax(X, axis=0).sum(axis=0), np.ones((3, 4)), "sums along axis=0")


def test_softmax_is_stable(sol):
    out = sol.softmax(np.array([[1000.0, 1000.0, 999.0], [-1000.0, -1000.0, -1001.0]]))
    finite(out, "softmax of huge logits (subtract the max before exp)")
    want = np.array([0.42231880, 0.42231880, 0.15536240])
    close(out[0], want, "softmax([1000, 1000, 999])")
    close(out[1], want, "softmax([-1000, -1000, -1001])")


def test_log_softmax(sol):
    X = np.random.default_rng(2).normal(size=(3, 6))
    out = sol.log_softmax(X)
    close(np.exp(out).sum(axis=-1), np.ones(3), "exp(log_softmax) row sums")
    out = sol.log_softmax(np.array([0.0, 2000.0]))
    finite(out, "log_softmax([0, 2000]) (log(softmax(x)) would give -inf here)")
    close(out, np.array([-2000.0, 0.0]), "log_softmax([0, 2000])")


def test_cross_entropy_value(sol):
    y = np.array([3, 1, 4, 1])
    loss = sol.cross_entropy(np.zeros((4, 10)), y)
    close(loss, np.log(10.0), "loss for uniform logits")
    logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]])
    close(sol.cross_entropy(logits, np.array([0, 1])), 0.3185418, "hand-computed example")
    big = np.array([[1000.0, 0.0], [0.0, 1000.0]])
    close(sol.cross_entropy(big, np.array([0, 1])), 0.0, "confident and right")
    close(sol.cross_entropy(big, np.array([1, 0])), 1000.0, "confident and wrong (must be 1000, not inf)")


def test_cross_entropy_grad(sol):
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(5, 4))
    y = rng.integers(0, 4, size=5)
    g = sol.cross_entropy_grad(logits, y)
    shape(g, (5, 4), "grad")
    want = numeric_grad(lambda: float(sol.cross_entropy(logits, y)), logits)
    close(g, want, "grad vs. numerical gradient (did you divide by N?)", rtol=1e-4, atol=1e-7)
    close(np.asarray(g).sum(axis=1), np.zeros(5), "each row of the gradient sums to 0", atol=1e-9)
