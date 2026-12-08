from collections import Counter
from itertools import combinations, permutations
from math import comb
from random import Random


def test_urn_against_exact_probabilities(sol):
    for red, blue, k, r in [(2, 1, 2, 2), (5, 6, 4, 2), (2, 4, 3, 0)]:
        exact = comb(red, r) * comb(blue, k-r) / comb(red+blue, k)
        trials = 12000
        got = sol.estimate_exact_red(red, blue, k, r, trials, Random(24))
        assert abs(got - exact) < .025, f"Expected an estimate near {exact:.3f}, got {got}"
        assert abs(got * trials - round(got * trials)) < 1e-8, "Return the fraction of successful trials."


def test_urn_certain_and_impossible_events(sol):
    for red, blue, k, r, want in [(0, 0, 0, 0, 1), (4, 0, 3, 3, 1), (2, 3, 5, 2, 1),
                                  (1, 4, 3, 2, 0), (2, 1, 3, 0, 0), (2, 4, 0, 1, 0)]:
        assert sol.estimate_exact_red(red, blue, k, r, 7, Random(99)) == want


def test_ids_ordered_pairs_are_uniform(sol):
    balls = ["a", "b", "c"]
    rng = Random(241)
    counts = Counter(tuple(sol.sample_ids(balls.copy(), 2, rng)) for _ in range(6000))
    assert set(counts) == set(permutations(balls, 2)), "Every ordered pair of distinct IDs must be possible."
    for count in counts.values():
        assert abs(count - 1000) < 170, "Sample uniformly over the current bag."


def test_ids_fill_the_hole_and_shrink_the_range(sol):
    class SecondSlot:
        def __init__(self):
            self.bounds = []

        def randrange(self, stop):
            self.bounds.append(stop)
            return 1

    balls = list("ABCDE")
    rng = SecondSlot()
    assert sol.sample_ids(balls, 2, rng) == ["B", "E"], "The second draw should see E in B's old slot."
    assert balls == ["A", "D", "C"]
    assert rng.bounds == [5, 4], "Use the remaining bag size on each draw."


def test_ids_empty_and_full_draws(sol):
    assert sol.sample_ids([], 0, Random(2)) == []
    assert sol.sample_ids([89, 2], 0, Random(2)) == []
    balls = [89, 2, 41]
    out = sol.sample_ids(balls, 3, Random(2))
    assert isinstance(out, list) and sorted(out) == [2, 41, 89]
    assert balls == [], "Drawing every ball should leave the bag empty."


def test_reservoir_stream_and_edge_cases(sol):
    stream = iter("abc")
    assert sol.reservoir_sample(stream, 0, Random(0)) == []
    assert next(stream) == "a", "With k=0 the iterator should remain untouched."
    assert sorted(sol.reservoir_sample(iter("aab"), 5, Random(2))) == ["a", "a", "b"]
    assert sol.reservoir_sample(iter([]), 3, Random(1)) == []


def test_reservoir_uniform_subsets(sol):
    rng = Random(242)
    counts = Counter(tuple(sorted(sol.reservoir_sample(iter(range(5)), 2, rng))) for _ in range(10000))
    assert set(counts) == set(combinations(range(5), 2)), "Each two-position subset should be possible."
    for count in counts.values():
        assert abs(count - 1000) < 170, "Check the admission probability and the replacement slot."
