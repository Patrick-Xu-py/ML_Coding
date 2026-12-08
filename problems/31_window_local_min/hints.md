Track both a FIFO queue and its sum. When the oldest value leaves, subtract it before computing the next mean.

---

At the midpoint, compare the value with its right neighbor. If the sequence slopes down, follow the slope right. Otherwise keep the midpoint in the left half.
