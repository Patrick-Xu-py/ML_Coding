# 29 · AdamW and a warmup-cosine schedule
<!-- lib: numpy | minutes: 25 | level: 3 -->

Write `AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, no_decay=())`. The parameter dictionary holds floating-point arrays. Each call to `step(grads)` receives the same keys and shapes. Update those arrays **in place**. Maintain one first and one second moment per parameter, initialized to zero, with one step counter shared by all parameters.

At step t (first update is t=1), form the exponential averages of g and g² and correct each for its initialization bias. Subtract lr times the corrected first moment divided by (sqrt(corrected second moment) + eps). For names outside no_decay, also subtract lr * weight_decay * the **old parameter**. The moments depend only on the supplied gradients.

Implement `lr_at(step, max_lr, warmup_steps, total_steps, min_lr=0.0)`. Assume 0 ≤ step ≤ total_steps and 0 ≤ warmup_steps < total_steps. Warm up linearly from zero to max_lr, then take a half cosine to min_lr at total_steps. With zero warmup start at max_lr.

**Hand check.** A weight of 2 with zero gradient, lr=0.1, and decay=0.2 becomes 1.96 on the first step. A bias of 2 listed in no_decay stays at 2.

**Follow-up.** If you add the decay term to the gradient before updating the moments, what changes on a coordinate whose recent gradients have been tiny?
