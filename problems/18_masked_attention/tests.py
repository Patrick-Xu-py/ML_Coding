import numpy as np

from _t import close


def check_mask(actual, expected):
    assert actual.dtype == np.bool_, "请返回布尔 mask。"
    close(actual, expected, "mask[batch, query, key]")


def test_core_causal_direction_and_padding(sol):
    valid = np.array([[True, False, True], [False, True, True], [False] * 3])
    check_mask(sol.causal_mask(valid), [
        [[1, 0, 0], [0, 0, 0], [1, 0, 1]],
        [[0, 0, 0], [0, 1, 0], [0, 1, 1]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    ])


def check_attention(sol, scores, values, allowed):
    """Independent oracle: collect visible keys before normalizing each row."""
    batch, heads, queries, _ = scores.shape
    expected_weights = np.zeros_like(scores)
    expected_context = np.zeros((batch, heads, queries, values.shape[-1]))
    for b, h, q in np.ndindex(batch, heads, queries):
        keys = np.flatnonzero(allowed[b, q])
        if keys.size:
            row = scores[b, h, q, keys]
            mass = np.exp(row - row.max())
            probs = mass / mass.sum()
            expected_weights[b, h, q, keys] = probs
            expected_context[b, h, q] = probs @ values[b, h, keys]

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        context, weights = sol.masked_attention(scores, values, allowed)
    close(weights, expected_weights, "weights")
    close(context, expected_context, "context")
    forbidden = ~np.broadcast_to(allowed[:, None], scores.shape)
    assert np.all(weights[forbidden] == 0), "被屏蔽的键必须得到精确的零权重。"
    empty = ~allowed.any(axis=-1)
    assert np.all(context.transpose(0, 2, 1, 3)[empty] == 0), "空行的 context 必须全零。"


def test_core_extreme_logits_and_empty_query(sol):
    scores = np.array([[[[-1000., 1000., -999.], [1000., 999., -1000.], [1., 2., 3.]]]])
    allowed = np.array([[[1, 0, 1], [1, 1, 0], [0, 0, 0]]], dtype=bool)
    values = np.array([[[[1., 0.], [2., 5.], [-1., 2.]]]])
    check_attention(sol, scores, values, allowed)


def test_core_heads_share_their_own_examples_mask(sol):
    rng = np.random.default_rng(18)
    allowed = np.array([[[1, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]],
                        [[0, 1, 0, 0], [0, 1, 1, 0], [1, 0, 1, 1]]], dtype=bool)
    for heads in (2, 3):
        check_attention(sol, rng.normal(size=(2, heads, 3, 4)),
                        rng.normal(size=(2, heads, 4, 5)), allowed)


def check_prediction(sol, key, expected, hint):
    answer = sol.PREDICTIONS[key]
    if answer is Ellipsis:
        raise NotImplementedError
    assert np.shape(answer) == np.shape(expected), hint
    assert np.allclose(answer, expected), hint


def test_predict_row_sums(sol):
    check_prediction(sol, "row_sums", (0.5, 1), "分别写下两种做法的分母，再把保留的权重加起来。")


def test_predict_mask_index(sol):
    check_prediction(sol, "mask_index", (1, 2, 3), "把三个 mask 轴和四个 scores 轴从右向左对齐。")


def test_predict_context_delta(sol):
    check_prediction(sol, "context_delta", (0, 6, 4, 3), "逐行算出位置 1 得到的权重，再乘以 value 的改变量。")


def test_packed_visibility(sol):
    ids = np.array([[7, 7, 4, 4, -1], [-1, 4, 4, 7, 7], [-1] * 5])
    expected = np.zeros((3, 5, 5), dtype=bool)
    for b, q, k in np.ndindex(expected.shape):
        expected[b, q, k] = k <= q and ids[b, q] >= 0 and ids[b, q] == ids[b, k]
    check_mask(sol.packed_mask(ids), expected)


def test_packed_value_change_stays_in_one_document(sol):
    ids = np.array([[7, 7, 4, 4, -1]])
    allowed = sol.packed_mask(ids)
    scores = np.zeros((1, 1, 5, 5))
    values = np.zeros((1, 1, 5, 1))
    before, _ = sol.masked_attention(scores, values, allowed)
    values[0, 0, 1, 0] += 12
    after, _ = sol.masked_attention(scores, values, allowed)
    close((after - before)[0, 0, :, 0], [0, 6, 0, 0, 0], "各位置的 context 改变量")
