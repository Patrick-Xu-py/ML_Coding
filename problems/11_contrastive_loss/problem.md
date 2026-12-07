# 11 · Contrastive loss for a dual encoder (InfoNCE)
<!-- lib: torch | minutes: 25 | level: 2 -->

How dense retrievers (DPR, E5, CLIP-style models) are trained. You get a batch of query
embeddings and document embeddings where `q[i]` and `d[i]` are a positive pair; every other
document in the batch is a negative for `q[i]`.

All three functions L2-normalize their inputs (cosine similarity), divide similarities by
`temperature`, and return a scalar tensor (mean over queries).

1. `info_nce(q, d, temperature=0.05)` — `q`, `d` are `(B, D)`.
   Cross-entropy over each row of the `(B, B)` similarity matrix with the diagonal as the label.
2. `symmetric_info_nce(q, d, temperature=0.05)` — average of query→doc and doc→query
   (the CLIP loss).
3. `info_nce_hard_negatives(q, d_pos, d_neg, temperature=0.05)` — `d_neg` is `(B, H, D)`:
   `H` mined hard negatives per query. The candidate set for **every** query is all `B`
   positives plus all `B·H` hard negatives (`B + B·H` candidates); the label of query `i`
   is its own positive.

## Follow-ups to be ready for
- What does the temperature do? What happens as it goes to 0, or to infinity?
- Why do bigger batches help? What do you do when the batch does not fit on one GPU? (cross-GPU negatives, GradCache, memory bank / MoCo)
- False negatives in the batch: why are they a problem, how do you handle them?
- Where do hard negatives come from? Why can "too hard" negatives hurt?
- What is the value of the loss for a randomly initialized model? (a useful sanity check)
