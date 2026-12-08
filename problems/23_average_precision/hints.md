In a displayed ranking, keep a running count of hits. When rank i is relevant, the precision at that point is hits / i. Start counting ranks at 1.

---

Sort the score-label pairs together. Trace scores [0.8, 0.8] on paper before deciding when to update precision.

---

If a group contains g positives out of P positives in the dataset, admitting the group increases recall by g / P. Multiply that by the cumulative precision after the whole group has entered.
