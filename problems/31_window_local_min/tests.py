import math


def test_rolling_mean(sol):
    for window in (1, 3, 20):
        stream = [4., 2., 9., 1., -5., .5, 0.]
        avg = sol.MovingAverage(window)
        for end, value in enumerate(stream, 1):
            recent = stream[max(0, end-window):end]
            assert math.isclose(avg.next(value), sum(recent)/len(recent), abs_tol=1e-12)


def test_any_local_minimum(sol):
    for a in ([4], [2, 1], [1, 2, 3], [8, 3, 6, 2, 7], [8, 3, 8, 3]):
        i = sol.local_min(a)
        assert 0 <= i < len(a)
        assert i == 0 or a[i] < a[i-1]
        assert i == len(a)-1 or a[i] < a[i+1]


def test_logarithmic_reads(sol):
    class Valley:
        reads = 0
        def __len__(self):
            return 1000001
        def __getitem__(self, i):
            assert isinstance(i, int) and 0 <= i < len(self)
            self.reads += 1
            assert self.reads <= 100, "Follow one slope; avoid a linear scan."
            return abs(i - 710023)
    assert sol.local_min(Valley()) == 710023
