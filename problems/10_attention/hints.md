Part 1 is four lines:

```
scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))     # (..., Tq, Tk)
if mask is not None:
    scores = scores.masked_fill(~mask, float("-inf"))
attn = scores.softmax(dim=-1)
return attn @ v, attn
```

Use `transpose(-2, -1)` rather than `.T` so it works with any number of leading dimensions. The mask is True = may attend, so the positions to fill with `-inf` are `~mask`.

---

Part 2 is about the shape gymnastics. Move the head dimension next to the batch so the Part 1 function can be reused unchanged:

```
B, T, D = x.shape
def split(t):   # (B, T, D) -> (B, H, T, d_head)
    return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
```

Merging back: `out.transpose(1, 2).contiguous().view(B, T, D)`. After `transpose` the memory is no longer contiguous and `view` raises, so call `contiguous()` (or use `reshape`).

---

The mask has to broadcast to (B, H, T, T):
- a (T, T) mask broadcasts as is;
- a (B, T, T) mask needs `mask.unsqueeze(1)` to become (B, 1, T, T). Otherwise B lines up with the H dimension and you get an error or, worse, a silently wrong result.

```
if mask is not None and mask.dim() == 3:
    mask = mask.unsqueeze(1)
out, _ = scaled_dot_product_attention(q, k, v, mask)
return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))
```
