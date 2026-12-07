The whole loss is "cross-entropy over a similarity matrix":

```
q = F.normalize(q, dim=-1); d = F.normalize(d, dim=-1)
logits = q @ d.T / temperature            # (B, B), row i = scores of query i against every document
labels = torch.arange(q.size(0), device=q.device)
return F.cross_entropy(logits, labels)
```

The positives are on the diagonal, so the labels are simply `arange(B)`. `F.cross_entropy` uses a stable log-softmax internally; do not exponentiate yourself.

---

Symmetric version: `logits.T` is the doc→query score matrix and the labels are still `arange(B)`:
`0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))`

---

Hard negatives: concatenate the candidates into one matrix with the positives in the first B rows, so the labels remain `arange(B)`:

```
B, H, D = d_neg.shape
cands = torch.cat([d_pos, d_neg.reshape(B * H, D)], dim=0)    # (B + B*H, D)
logits = F.normalize(q, dim=-1) @ F.normalize(cands, dim=-1).T / temperature   # (B, B + B*H)
```

In the interview, say the shape `(B, B + B*H)` out loud before writing it. It makes the plan obvious.
