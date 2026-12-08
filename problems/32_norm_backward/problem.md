# 32 · LayerNorm backward and RMSNorm in NumPy
<!-- lib: numpy | minutes: 20 | level: 3 -->

Implement `layernorm_forward(x, gamma, beta, eps=1e-5)` for x shaped (N, D) and affine vectors shaped (D,). Center and normalize each row using its population variance and epsilon inside the square root. Return (output, cache). You choose the cache format.

Implement `layernorm_backward(dout, cache)` and return (dx, dgamma, dbeta). Compute analytical gradients using NumPy reductions, without autograd or numerical differencing in your implementation. The upstream gradient dout has the same shape as x.

Implement `rmsnorm(x, weight, eps=1e-6)` using the per-row root mean square with epsilon inside the square root. Multiply by the feature weight. For a constant nonzero row, LayerNorm returns beta, while RMSNorm preserves the sign of the row before applying the weight.

**Follow-up.** The sum of dx across a row should be zero up to roundoff. What invariance of LayerNorm explains this? How would you gradient-check a nonuniform upstream derivative?
