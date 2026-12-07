Use optimizer.zero_grad() to clear the gradient buffer. Squaring the residual elementwise and then taking its mean gives a scalar.

---

Keep the loss as a tensor through backward(). Convert it to a Python number for the return value.
