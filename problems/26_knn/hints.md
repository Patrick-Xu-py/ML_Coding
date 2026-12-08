Squared distance gives the same neighbor order as distance. Keep a query axis and a training-row axis.

---

Use partition to find the k-th distance, take strictly closer rows, then fill the remaining slots from the tied rows in index order.

---

np.unique with return_counts gives the labels in sorted order, which makes the vote tie rule easy to implement.
