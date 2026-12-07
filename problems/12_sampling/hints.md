`top_k_filter`: use the k-th largest value of each row as a threshold and fill everything below it with `-inf`:

```
k = min(k, logits.size(-1))
kth = torch.topk(logits, k, dim=-1).values[..., -1:]      # (..., 1)
return logits.masked_fill(logits < kth, float("-inf"))
```

`masked_fill` (no underscore) returns a new tensor and leaves the input alone.

---

`top_p_filter`: sort → cumulative probability → decide what to drop in sorted space → scatter back to the original positions.

```
sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
probs = sorted_logits.softmax(dim=-1)
cum = probs.cumsum(dim=-1)
remove = (cum - probs) >= p          # the mass BEFORE me already reaches p, so I am not needed
```

Use `cum - probs` (cumulative mass excluding the token itself) rather than `cum > p`: the token that crosses the threshold is kept, and the first token is always kept because the mass before it is 0.

Back to the original order: `remove_orig = remove.scatter(-1, sorted_idx, remove)`, then `logits.masked_fill(remove_orig, -inf)`.

---

`sample_next`:

```
if temperature == 0: return logits.argmax(dim=-1)
logits = logits / temperature
if top_k is not None: logits = top_k_filter(logits, top_k)
if top_p is not None: logits = top_p_filter(logits, top_p)
probs = logits.softmax(dim=-1)
return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
```

`generate`: decorate it with `@torch.no_grad()`; in the loop `logits = model(idx)[:, -1, :]`, sample to get (B,), then `idx = torch.cat([idx, nxt[:, None]], dim=1)`. `torch.cat` builds a new tensor, so the caller's prompt is untouched.
