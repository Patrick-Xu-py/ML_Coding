- `causal_mask`: `torch.tril(torch.ones(T, T, dtype=torch.bool))`.
- `cosine_sim_matrix`: `F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T`.
- `gather_label_logprobs`: first `logp = F.log_softmax(logits, dim=-1)`, then
  `logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)`.
  The index passed to `gather` must have as many dimensions as the input, hence `unsqueeze(-1)` and `squeeze(-1)`.

---

- `masked_mean_pool`: `m = attention_mask.unsqueeze(-1).to(h.dtype)` (now (B, T, 1)), then
  `(h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)`.
- `pad_batch`: `T = max(len(s) for s in seqs)`, `ids = torch.full((B, T), pad_id, dtype=torch.long)`, and in a loop `ids[i, :len(s)] = s`.
  Build the mask from the lengths: `torch.arange(T)[None, :] < lengths[:, None]`. Do not use `ids != pad_id` — a real token can be equal to pad_id.

---

The five lines of `train_step`, in an order you should be able to recite:

```
optimizer.zero_grad()
loss = loss_fn(model(x), y)
loss.backward()
optimizer.step()
return loss.item()
```

Gradients **accumulate** in PyTorch, so clear them every step. Return `loss.item()` rather than the tensor, otherwise the computation graph stays referenced.
