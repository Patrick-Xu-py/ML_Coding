AUC = P(a random positive scores higher than a random negative) + ½·P(they tie).
That is the Mann–Whitney U statistic, which can be computed from **ranks**:

AUC = (sum of the ranks of the positives − n_pos·(n_pos+1)/2) / (n_pos · n_neg)

where the ranks are the 1-based positions after sorting all scores ascending.

---

Ties: tied samples all receive the **average** of the ranks they occupy. That makes a tied positive/negative pair contribute exactly ½.

Average ranks without scipy:

```
order = np.argsort(scores, kind="mergesort")
s_sorted = scores[order]
# start position and size of every group of equal scores
_, first, counts = np.unique(s_sorted, return_index=True, return_counts=True)
avg_rank_per_group = first + (counts + 1) / 2          # 1-based average rank
ranks_sorted = np.repeat(avg_rank_per_group, counts)
ranks = np.empty(N); ranks[order] = ranks_sorted
```

---

`grouped_auc`: `for g in np.unique(groups): mask = groups == g`; skip the group if its `y` has a single class, otherwise `total += mask.sum() * roc_auc(y[mask], s[mask])` and `weight += mask.sum()`. `raise ValueError` when `weight == 0`.
(Looping over groups is fine; to go faster, sort by group and `np.split`.)
