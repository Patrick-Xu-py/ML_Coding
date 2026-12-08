# 22 · BatchNorm in training and inference
<!-- lib: torch | minutes: 30 | level: 2 -->

A model trains on batches and later serves one example at a time. Implement `BatchNorm1d(num_features, eps=1e-5, momentum=0.1)` so that a saved checkpoint contains everything needed for inference. Use basic tensor operations and autograd. Implement the normalization and running updates yourself.

| Input | One channel's observations during training |
|---|---|
| `(N, C)` | The N examples |
| `(N, C, L)` | All N × L values at that channel |

The channel count C equals `num_features`. Register trainable vectors `weight` and `bias` initialized to ones and zeros, and persistent buffers `running_mean` and `running_var` initialized to zeros and ones. All four have shape `(C,)`.

**Training.** Compute each channel's batch mean and population variance (divide by m, the number of observations per channel). Return `weight * (x - mean) / sqrt(variance + eps) + bias`, broadcasting along the channel axis. Update both running buffers once per forward pass using `new = (1 - momentum) * old + momentum * batch_stat`. For the running variance, use the sample variance (divide by m − 1). Keep these updates outside the autograd graph. If m is 1, raise `ValueError` before updating either buffer.

**Evaluation.** When the caller uses `model.eval()`, use the stored running mean and variance. A single example is valid, and inference must preserve both buffers.

**Hand check.** Start with one channel, inputs 1 and 3, `eps=1`, and `momentum=0.5`. The training outputs are approximately −0.7071 and +0.7071. The updated running mean is 1 and the updated running variance is 1.5. An evaluation input of 1 then produces 0 with the initial affine parameters.

## Interview follow-ups

1. With input shape `(1, C, 8)`, how many observations contribute to each channel? Why can training succeed here while `(1, C)` is rejected?
2. A sample's prediction changes when a different example joins the inference batch. Which mode or statistics would you inspect first? How would you reproduce the issue with two forward calls?
3. For a causal language model, which tokens contribute to a training statistic if you apply BatchNorm to `(B, C, T)`? Compare this with LayerNorm over the final feature axis of `(B, T, C)`.
