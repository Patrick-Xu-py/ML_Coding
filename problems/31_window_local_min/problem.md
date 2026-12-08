# 31 · Two warm-ups: rolling mean and local minimum
<!-- lib: python | minutes: 15 | level: 2 -->

**Streaming.** Implement `MovingAverage(window)` and `next(value)`. After each arrival, return the mean of the most recent window values, using all values so far until the window fills. Assume a positive window. Each call must take O(1) time and retain at most O(window) values. For window 3, the stream [4, 2, 9, 1] yields [4, 3, 5, 4].

**Binary search.** Implement `local_min(values)` for a nonempty indexable sequence with unequal adjacent values. Return any index whose value is strictly less than both neighbors. Treat an absent endpoint neighbor as positive infinity. Use O(log n) indexed reads and O(1) extra space. For [8, 3, 6, 2, 7], either 1 or 3 is valid.

**Follow-ups.** What invariant lets you discard half of the search interval? Why would a rolling median need more state than a rolling sum?
