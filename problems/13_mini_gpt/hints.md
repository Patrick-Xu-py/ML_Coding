List the modules before writing anything. Each one is small:

- `CausalSelfAttention`: three Linear layers for `q/k/v` (or one `nn.Linear(d, 3d)` followed by `chunk(3, dim=-1)`) plus an output Linear. The forward pass is problem 10 with a fixed lower-triangular mask.
- `Block`: `ln1, attn, ln2, mlp`, where `mlp = nn.Sequential(nn.Linear(d, 4d), nn.GELU(), nn.Linear(4d, d))`.
- `MiniGPT`: `tok_emb = nn.Embedding(vocab, d)`, `pos_emb = nn.Embedding(block_size, d)`, `blocks = nn.ModuleList([...])`, `ln_f = nn.LayerNorm(d)`, `lm_head = nn.Linear(d, vocab)`.

The blocks must go in an `nn.ModuleList`. In a plain Python list their parameters are not registered and the optimizer never sees them.

---

Attention forward:

```
B, T, D = x.shape
q = self.q(x).view(B, T, H, D // H).transpose(1, 2)        # (B, H, T, d_head); same for k, v
att = q @ k.transpose(-2, -1) / math.sqrt(D // H)          # (B, H, T, T)
mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
att = att.masked_fill(~mask, float("-inf")).softmax(dim=-1)
out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
return self.proj(out)
```

`MiniGPT.forward`:

```
B, T = idx.shape
pos = torch.arange(T, device=idx.device)
x = self.tok_emb(idx) + self.pos_emb(pos)                  # (T, D) broadcasts to (B, T, D)
for blk in self.blocks: x = blk(x)
logits = self.lm_head(self.ln_f(x))
loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
```

`F.cross_entropy` wants (N, C) and (N,), so flatten (B, T, V) to (B·T, V).

---

`generate`:

```
for _ in range(max_new_tokens):
    logits, _ = self(idx[:, -self.block_size:])            # feed only the last block_size tokens
    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)    # (B, 1)
    idx = torch.cat([idx, nxt], dim=1)
return idx
```

So `__init__` has to store `self.block_size = block_size`.

Debugging table:
- the causality test fails: the mask is the wrong way round, or never applied.
- the loss will not go down: a residual connection is missing (`x = attn(ln1(x))`), or there is no positional embedding.
- the initial loss is close to 0: the targets are being fed in as inputs.
