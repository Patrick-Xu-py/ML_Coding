import ast

import numpy as np

# Every expected answer below is computed by running NumPy, never typed in by hand.

PREDICT_SHAPES = {
    "p01": ((3, 4), (4,)),
    "p02": ((3, 4), (3,)),
    "p03": ((3, 4), (3, 1)),
    "p04": ((3, 1), (1, 4)),
    "p05": ((5,), (5, 1)),
    "p06": ((2, 3, 4), (3, 4)),
    "p07": ((2, 3, 4), (2, 3)),
    "p08": ((2, 3, 4), (2, 3, 1)),
    "p09": ((6, 1, 5), (1, 7, 5)),
    "p10": ((4, 4), (4,)),
    "p11": ((3,), ()),
    "p12": ((8, 1, 6, 1), (7, 1, 5)),
}


def _unanswered(ans):
    return ans is Ellipsis or ans is None


def _as_shape(key, ans):
    """A student's answer -> a tuple of ints or the string 'error'."""
    if isinstance(ans, str):
        if ans.strip().lower() == "error":
            return "error"
    elif isinstance(ans, (int, np.integer)) and not isinstance(ans, bool):
        return (int(ans),)
    elif isinstance(ans, (tuple, list)) and all(isinstance(v, (int, np.integer)) for v in ans):
        return tuple(int(v) for v in ans)
    raise AssertionError('%s: write a shape tuple such as (3, 4), or the string "error". Got %r.' % (key, ans))


def _shape_or_error(fn):
    try:
        return tuple(np.shape(fn()))
    except ValueError:
        return "error"


def _make_predict(key):
    a, b = PREDICT_SHAPES[key]

    def test(sol):
        ans = sol.PREDICT.get(key, ...)
        if _unanswered(ans):
            raise NotImplementedError
        got = _as_shape(key, ans)
        want = _shape_or_error(lambda: np.zeros(a) + np.zeros(b))
        assert got == want, ("%s: %s + %s is not %s. Line the two shapes up on the right and walk leftwards."
                             % (key, a, b, '"error"' if got == "error" else got))
    return test


for _key in PREDICT_SHAPES:
    globals()["test_predict_" + _key] = _make_predict(_key)


# ----------------------------- Part 2 -----------------------------

def _same(got, want, name):
    got = np.asarray(got)
    want = np.asarray(want)
    assert got.shape == want.shape, "%s: expected shape %s, got %s" % (name, want.shape, got.shape)
    if np.allclose(got, want):
        return
    if want.size <= 8:
        raise AssertionError("%s: right shape, wrong values. Expected %s, got %s" % (name, want.tolist(), got.tolist()))
    idx = tuple(int(i) for i in np.argwhere(~np.isclose(got, want))[0])
    raise AssertionError("%s: right shape, wrong values, first at index %s (expected %s, got %s)"
                         % (name, idx, want[idx].tolist(), got[idx].tolist()))


def test_center_rows(sol):
    X = np.array([[1., 2., 3.], [10., 20., 60.]])
    before = X.copy()
    _same(sol.center_rows(X), [[-1., 0., 1.], [-20., -10., 30.]], "center_rows on (2, 3)")
    assert np.array_equal(X, before), "center_rows: do not modify the input"
    _same(sol.center_rows(np.array([[1., 3.], [10., 20.]])), [[-1., 1.], [-5., 5.]],
          "center_rows on a square (2, 2) input")
    _same(sol.center_rows(np.array([[4.], [7.], [9.]])), np.zeros((3, 1)), "center_rows on (3, 1)")


def test_outer_sum(sol):
    _same(sol.outer_sum(np.array([1., 2., 3.]), np.array([10., 20.])), [[11., 21.], [12., 22.], [13., 23.]],
          "outer_sum with N=3, M=2")
    _same(sol.outer_sum(np.array([0., 10.]), np.array([1., 2.])), [[1., 2.], [11., 12.]],
          "outer_sum with N == M (rows must follow a, columns must follow b)")
    _same(sol.outer_sum(np.array([5.]), np.array([1., 2., 3.])), [[6., 7., 8.]], "outer_sum with N=1")


def test_add_time_bias(sol):
    _same(sol.add_time_bias(np.zeros((1, 2, 2)), np.array([1., 2.])), [[[1., 1.], [2., 2.]]],
          "add_time_bias with T == D (the bias must vary along T)")
    rng = np.random.default_rng(0)
    tokens, bias = rng.normal(size=(2, 3, 4)), rng.normal(size=3)
    want = tokens.copy()
    for t in range(3):
        want[:, t, :] += bias[t]
    _same(sol.add_time_bias(tokens, bias), want, "add_time_bias on (2, 3, 4)")
    tokens, bias = rng.normal(size=(3, 3, 3)), rng.normal(size=3)
    want = tokens.copy()
    for t in range(3):
        want[:, t, :] += bias[t]
    _same(sol.add_time_bias(tokens, bias), want, "add_time_bias with B == T == D")


def test_length_mask(sol):
    out = np.asarray(sol.length_mask(np.array([2, 5, 0]), 5))
    assert out.dtype == bool, "length_mask: expected a boolean array, got dtype %s" % out.dtype
    _same(out, np.array([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=bool), "length_mask with B=3, T=5")
    out = np.asarray(sol.length_mask(np.array([1, 3, 0, 4]), 4))
    _same(out, np.array([[1, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=bool), "length_mask with B == T")


def test_pair_mask(sol):
    valid = np.array([[True, True, False], [False, True, True]])
    out = np.asarray(sol.pair_mask(valid))
    assert out.dtype == bool, "pair_mask: expected a boolean array, got dtype %s" % out.dtype
    want = np.array([np.outer(v, v) for v in valid])
    _same(out, want, "pair_mask with B=2, T=3")
    valid = np.array([[True, False, True], [True, True, False], [False, False, True]])
    want = np.array([np.outer(v, v) for v in valid])
    _same(sol.pair_mask(valid), want, "pair_mask with B == T")


def test_no_loops_or_tiling(sol):
    # Only meaningful once all five functions exist.
    sol.center_rows(np.ones((2, 2)))
    sol.outer_sum(np.ones(2), np.ones(2))
    sol.add_time_bias(np.ones((1, 2, 2)), np.ones(2))
    sol.length_mask(np.array([1, 2]), 2)
    sol.pair_mask(np.ones((2, 2), dtype=bool))
    with open(sol.__file__, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    banned_nodes = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
    banned_names = {"tile", "repeat", "broadcast_to", "vectorize", "meshgrid"}
    for node in ast.walk(tree):
        assert not isinstance(node, banned_nodes), "line %d: no loops or comprehensions in this lesson" % node.lineno
        name = getattr(node, "attr", None) or getattr(node, "id", None)
        assert name not in banned_names, "line %d: np.%s copies data; let broadcasting stretch the axis" % (node.lineno, name)


# ----------------------------- Part 3 -----------------------------

def _inplace(x, y):
    x += y
    return x


_X53 = np.zeros((5, 3))
_XSQ = np.array([[1., 3.], [10., 20.]])
_A3, _B4 = np.zeros(3), np.zeros(4)
_TOK, _BIAS = np.zeros((1, 2, 2)), np.array([1., 2.])
_LEN = np.array([1, 3, 0, 4])
_VALID = np.zeros((2, 3), dtype=bool)
_PRED, _Y = np.zeros((100, 1)), np.zeros(100)

FOLLOWUPS = {
    "f01": ("shape", lambda: _X53.mean(axis=1)),
    "f02": ("shape", lambda: _X53.mean(axis=1, keepdims=True)),
    "f03": ("shape", lambda: _X53 - _X53.mean(axis=1)),
    "f04": ("value", lambda: _XSQ - _XSQ.mean(axis=1)),
    "f05": ("shape", lambda: _A3[:, None] + _B4),
    "f06": ("shape", lambda: _A3 + _B4[:, None]),
    "f07": ("shape", lambda: _A3[:, None] + _B4[:, None]),
    "f08": ("value", lambda: _TOK + _BIAS),
    "f09": ("value", lambda: _TOK + _BIAS[:, None]),
    "f10": ("shape", lambda: np.arange(6) < _LEN),
    "f11": ("shape", lambda: np.arange(6) < _LEN[:, None]),
    "f12": ("shape", lambda: np.arange(4) < _LEN),
    "f13": ("shape", lambda: _VALID[:, :, None] & _VALID[:, None, :]),
    "f14": ("shape", lambda: _VALID[:, None] & _VALID),
    "f15": ("shape", lambda: _PRED - _Y),
    "f16": ("int", lambda: np.broadcast_shapes((1000, 1, 64), (1, 2000, 64))),
    "f17": ("shape", lambda: _inplace(np.zeros(3), np.ones((2, 3)))),
    "f18": ("shape", lambda: _inplace(np.zeros((2, 3)), np.ones(3))),
}


def _make_followup(key):
    kind, fn = FOLLOWUPS[key]

    def test(sol):
        ans = sol.FOLLOWUP.get(key, ...)
        if _unanswered(ans):
            raise NotImplementedError
        if kind == "shape":
            assert _as_shape(key, ans) == _shape_or_error(fn), "%s: not right. Align the shapes in the comment and try again." % key
        elif kind == "int":
            assert isinstance(ans, (int, np.integer)) and not isinstance(ans, bool), "%s: write a plain integer. Got %r." % (key, ans)
            assert int(ans) == int(np.prod(fn())), "%s: not right. Work out the result shape first, then multiply." % key
        else:
            want = np.asarray(fn(), dtype=float)
            try:
                got = np.asarray(ans, dtype=float)
            except (TypeError, ValueError):
                raise AssertionError("%s: write a nested list of numbers. Got %r." % (key, ans))
            assert got.shape == want.shape, "%s: expected a nested list with shape %s, got shape %s" % (key, want.shape, got.shape)
            assert np.allclose(got, want), "%s: right shape, wrong numbers. Which axis does the short array line up with?" % key
    return test


for _key in FOLLOWUPS:
    globals()["test_followup_" + _key] = _make_followup(_key)
