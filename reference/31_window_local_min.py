from collections import deque


class MovingAverage:
    def __init__(self, window):
        self.window = window
        self.values = deque()
        self.total = 0.0

    def next(self, value):
        if len(self.values) == self.window:
            self.total -= self.values.popleft()
        self.values.append(value)
        self.total += value
        return self.total / len(self.values)


def local_min(values):
    left, right = 0, len(values) - 1
    while left < right:
        mid = (left + right) // 2
        if values[mid] > values[mid + 1]:
            left = mid + 1
        else:
            right = mid
    return left
