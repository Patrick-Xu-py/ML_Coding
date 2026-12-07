# 06 · ROC AUC (and grouped AUC)
<!-- lib: numpy | minutes: 20 | level: 2 -->

1. `roc_auc(y_true, scores)` — area under the ROC curve.
   - `y_true` `(N,)` in `{0, 1}`, `scores` `(N,)` floats (higher = more positive)
   - must be **O(N log N)** — the O(N²) "compare all pairs" version is the definition, not the answer
   - **ties**: a (positive, negative) pair with equal scores counts as half a correct pair
   - raise `ValueError` if `y_true` contains only one class
2. `grouped_auc(y_true, scores, groups)` — the per-query AUC used for ranking models ("GAUC"):
   compute `roc_auc` inside each group (`groups` is `(N,)` group ids, e.g. query ids) and
   return the average **weighted by group size**. Groups with only one class are skipped.
   Raise `ValueError` if no group is usable.

## Example

```python
roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])   # 0.75
roc_auc([0, 1], [0.5, 0.5])                     # 0.5 (tie)
```

## Follow-ups to be ready for
- State the probabilistic interpretation of AUC in one sentence.
- Why is AUC unchanged if you apply `log` or any monotonic transform to the scores? Is that good or bad?
- When is PR-AUC the better metric?
- A ranking model has high global AUC but low grouped AUC. What does that tell you?
