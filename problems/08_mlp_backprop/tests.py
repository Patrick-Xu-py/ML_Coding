import numpy as np
from _t import close, numeric_grad, shape


def _data(n=12, d=5, c=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.integers(0, c, size=n)


def test_forward(sol):
    X, _ = _data()
    m = sol.MLP(5, 8, 3, seed=1)
    out = m.forward(X)
    shape(out, (12, 3), "logits")
    p = m.params
    close(out, np.maximum(X @ p["W1"] + p["b1"], 0) @ p["W2"] + p["b2"], "logits")
    p["b2"] += 100.0
    close(m.forward(X), out + 100.0, "forward must read self.params every call (b2 was changed after construction)")


def test_loss(sol):
    X, y = _data()
    m = sol.MLP(5, 8, 3, seed=1)
    for k in m.params:
        m.params[k] = np.zeros_like(m.params[k])
    close(m.loss(X, y), np.log(3.0), "loss with all-zero parameters should be log(3)")
    m = sol.MLP(5, 8, 3, seed=1)
    m.params["W2"] *= 1e4
    assert np.isfinite(m.loss(X, y)), "loss overflowed for large logits -- use a stable log-softmax"


def test_backward_shapes(sol):
    X, y = _data()
    m = sol.MLP(5, 8, 3, seed=1)
    grads = m.backward(X, y)
    assert set(grads) == {"W1", "b1", "W2", "b2"}, "backward should return keys W1, b1, W2, b2; got %s" % sorted(grads)
    for k in grads:
        shape(np.asarray(grads[k]), m.params[k].shape, "grad of " + k)


def test_gradient_check(sol):
    X, y = _data(seed=2)
    m = sol.MLP(5, 8, 3, seed=3)
    m.params["b1"] = np.random.default_rng(4).normal(size=8) * 0.5   # non-zero biases make the check stricter
    m.params["b2"] = np.random.default_rng(5).normal(size=3) * 0.5
    grads = m.backward(X, y)
    for k in ("W2", "b2", "W1", "b1"):
        want = numeric_grad(lambda: float(m.loss(X, y)), m.params[k])
        close(grads[k], want, "d loss / d %s vs. numerical gradient" % k, rtol=1e-4, atol=1e-7)


def test_step(sol):
    X, y = _data()
    m = sol.MLP(5, 8, 3, seed=1)
    before = {k: v.copy() for k, v in m.params.items()}
    grads = m.backward(X, y)
    m.step(grads, 0.1)
    for k in before:
        close(m.params[k], before[k] - 0.1 * np.asarray(grads[k]), "params[%s] after step" % k)


def test_fit_xor(sol):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(400, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)        # XOR-like: not linearly separable
    m = sol.MLP(2, 32, 2, seed=0)
    losses = m.fit(X, y, lr=0.5, epochs=500)
    assert len(losses) == 500, "fit should return one loss per epoch"
    assert losses[-1] < losses[0], "loss did not go down"
    acc = (np.argmax(m.forward(X), axis=1) == y).mean()
    assert acc > 0.93, "train accuracy %.3f on XOR-like data (expected > 0.93)" % acc
