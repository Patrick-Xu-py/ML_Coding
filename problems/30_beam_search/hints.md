Keep raw score and token prefix together. EOS hypotheses kept at one step must never appear in the next call to step_fn.

---

Ranking all parents' children together matters. Taking the best child of each parent separately can miss two strong siblings.

---

Length normalization applies when ranking final candidates. Include the last live beam if the token limit interrupted decoding.
