Cache the normalized rows, inverse standard deviations and feature scales. The upstream gradient for normalized features is dout times gamma.

---

Sum dout over rows to find dbeta. For dgamma, weight dout by the corresponding normalized features before summing.

---

For dx, remove the row mean of the upstream feature gradient and subtract its mean product with the normalized features times those features. Apply the inverse standard deviation.
