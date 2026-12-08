Negate the scores so that the largest come first. After `argpartition`, slice the first k columns: those are the right candidates in the wrong order.

---

Gather the k candidate scores with `np.take_along_axis(scores, part, axis=1)`, argsort those k (negated) along axis 1, and apply that order to both the candidate indices and their scores with `take_along_axis` again.
