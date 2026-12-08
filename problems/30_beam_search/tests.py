import numpy as np


def test_width_changes_decision(sol):
    probs = np.array([[0, .6, .4, 0], [0, .51, 0, .49], [0, 0, .01, .99]])
    def step(prefixes):
        assert all(p[-1] != 3 for p in prefixes)
        with np.errstate(divide="ignore"):
            return np.log(probs[[p[-1] for p in prefixes]])
    for width, tokens, prob in [(1, [1, 1], .306), (2, [2, 3], .396)]:
        got, score = sol.beam_search(step, 0, 3, width, 2)
        assert got == tokens
        np.testing.assert_allclose(score, np.log(prob))


def test_eos_pool_and_length_penalty(sol):
    def step(prefixes):
        assert all(p[-1] != 2 for p in prefixes), "Retire EOS before the next model call."
        with np.errstate(divide="ignore"):
            return np.log([[0., .45, .55] if len(p) == 1 else [0., 0., 1.] for p in prefixes])
    for alpha, tokens, want in [(0., [2], np.log(.55)), (1., [1, 2], np.log(.45)/2)]:
        got, score = sol.beam_search(step, 0, 2, 4, 5, alpha)
        assert got == tokens
        np.testing.assert_allclose(score, want)


def test_two_siblings_and_final_tie(sol):
    def step(prefixes):
        rows = {0: [0, .7, .3, 0], 1: [0, .5, .5, 0], 2: [0, 0, 0, 1]}
        with np.errstate(divide="ignore"):
            return np.log([rows[p[-1]] for p in prefixes])
    got, score = sol.beam_search(step, 0, 3, 2, 2)
    assert got == [1, 1]
    np.testing.assert_allclose(score, np.log(.35))
