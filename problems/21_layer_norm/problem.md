# 21 · LayerNorm from scratch
<!-- lib: torch | minutes: 20 | level: 2 -->

A Transformer block receives hidden states shaped `(B, T, D)`. Each token needs its own mean and variance across its D features. Changing one token should leave every other token's output alone.

Implement `LayerNorm(normalized_shape, eps=1e-5)` as a PyTorch module. Use tensor operations and autograd. Implement the normalization yourself without calling a built-in normalization layer or function.

- `normalized_shape` is a positive integer or a nonempty tuple of positive integers. The input is a floating-point tensor whose trailing dimensions match that shape. With `normalized_shape=(H, W)`, compute one set of statistics jointly over both trailing axes for every leading index.
- Compute the mean and **population variance** of each group. Divide the centered values by `sqrt(variance + eps)`.
- Apply trainable parameters named `weight` and `bias`, both shaped like `normalized_shape`. Initialize them to ones and zeros respectively. Return the same shape as the input and support gradients for the input and both parameters.
- Use the current input's statistics in both training and evaluation.

**Hand check.** With default affine parameters and `eps=1`, a token `[1, 3]` has mean 2 and variance 1. Its output is `[-1/√2, 1/√2]`. A constant token `[5, 5]` produces two zeros. These results still hold when both tokens appear in the same sequence.

## Interview follow-ups

1. A colleague normalizes over `(T, D)` in a causal decoder. How could changing a future token alter an earlier prediction? Construct a two-token example.
2. What happens to the output and the input gradient when the normalized dimension has size one? What role does the bias play?
3. How would you change the calculation to implement RMSNorm? Would adding the same constant to all features still leave the result unchanged?
