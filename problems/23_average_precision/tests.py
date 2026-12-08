from math import isclose


def test_ranked_missing_documents(sol):
    assert isclose(sol.ranked_ap([1, 0, 1], 2), 5 / 6)
    assert isclose(sol.ranked_ap([1, 0, 1], 3), 5 / 9)
    assert isclose(sol.ranked_ap([0, 0, 1], 1), 1 / 3)


def test_ranked_empty_or_no_hits(sol):
    for labels, total in (([], 0), ([], 3), ([0, 0], 0), ([0], 4)):
        assert sol.ranked_ap(labels, total) == 0


def test_score_all_tied(sol):
    for labels in ([1, 0, 0], [0, 1, 0], [0, 0, 1]):
        assert isclose(sol.score_ap(labels, [.8] * 3), 1 / 3), "A tied group must enter together."


def test_score_unsorted_with_multiple_thresholds(sol):
    scores = [3., -2., 5., 3., 3., -1.]
    labels = [1, 0, 0, 0, 1, 1]
    original = (labels.copy(), scores.copy())
    # Threshold 3 adds two hits at precision 2/4. Threshold -1 adds one at 3/5.
    assert isclose(sol.score_ap(labels, scores), (2 / 3) * (2 / 4) + (1 / 3) * (3 / 5))
    assert (labels, scores) == original


def test_score_distinct_scores_and_edge_cases(sol):
    assert isclose(sol.score_ap([1, 1, 0], [-9., 4., 0.]), 5 / 6)
    assert sol.score_ap([], []) == 0
    assert sol.score_ap([0, 0], [2., 1.]) == 0
    assert sol.score_ap([1, 1], [0., 0.]) == 1
