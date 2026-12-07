# 08 · Two-layer MLP with manual backprop
<!-- lib: numpy | minutes: 35 | level: 3 -->

No autograd. A two-layer classifier in NumPy:

```
h      = relu(X @ W1 + b1)          X: (N, d_in)   W1: (d_in, d_hidden)   b1: (d_hidden,)
logits = h @ W2 + b2                               W2: (d_hidden, d_out)  b2: (d_out,)
loss   = mean cross-entropy(logits, y)             y: (N,) integer class ids
```

`__init__` is given: parameters live in the dict `self.params` with keys
`"W1", "b1", "W2", "b2"` (the tests perturb these for a numerical gradient check, so keep
the names and read the parameters from the dict every time). Implement:

1. `forward(X)` → `logits` `(N, d_out)`
2. `loss(X, y)` → float, mean cross-entropy (numerically stable)
3. `backward(X, y)` → dict with the same four keys: gradient of `loss(X, y)` w.r.t. each
   parameter, each with the same shape as its parameter
4. `step(grads, lr)` — in-place SGD update
5. `fit(X, y, lr=0.5, epochs=200)` — full-batch gradient descent, returns the list of
   per-epoch losses

## Follow-ups to be ready for
- Walk through the shapes of every intermediate in the backward pass.
- What is the gradient of ReLU at 0? Does it matter?
- Why does zero-initializing `W1` and `W2` fail? Why He initialization for ReLU?
- How would you gradient-check an implementation? Why central differences?
- Add L2 weight decay / dropout / a third layer: what changes in `backward`?
