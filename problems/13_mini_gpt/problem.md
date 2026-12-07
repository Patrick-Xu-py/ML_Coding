# 13 · Mini GPT: decoder-only transformer from scratch
<!-- lib: torch | minutes: 45 | level: 3 -->

Put the pieces together: a small decoder-only language model. You may use `nn.Linear`,
`nn.Embedding`, `nn.LayerNorm`, `nn.ModuleList`, activations and `F.cross_entropy` — but
**not** `nn.MultiheadAttention`, `nn.TransformerDecoderLayer`, `nn.Transformer*` or
`F.scaled_dot_product_attention`. Reuse your own attention from problem 10 by retyping it;
that is the practice.

```python
model = MiniGPT(vocab_size, block_size, n_layer=2, n_head=2, d_model=64)
logits, loss = model(idx, targets=None)
out = model.generate(idx, max_new_tokens)
```

**Architecture** (GPT-2 style, pre-LayerNorm, no dropout):

```
x = tok_emb(idx) + pos_emb(positions)          # learned absolute positions, (B, T, d_model)
for each block:
    x = x + attn(ln1(x))                        # causal multi-head self-attention
    x = x + mlp(ln2(x))                         # Linear(d, 4d) -> GELU -> Linear(4d, d)
logits = lm_head(ln_f(x))                       # (B, T, vocab_size)
```

**`forward(idx, targets=None)`**
- `idx` is `(B, T)` long with `T <= block_size`
- returns `(logits, loss)`; `logits` is `(B, T, vocab_size)`
- `loss` is `None` when `targets` is `None`, otherwise the mean cross-entropy between
  `logits[b, t]` and `targets[b, t]` over all positions (a scalar tensor)
- position `t` must not see positions `> t`

**`generate(idx, max_new_tokens)`** — greedy decoding (argmax), returns `(B, T + max_new_tokens)`.
If the sequence grows beyond `block_size`, feed only the last `block_size` tokens to the model.

The tests train your model for a few hundred steps on a toy sequence, so it has to actually learn.

## Follow-ups to be ready for
- Pre-LN vs post-LN: what changes, why is pre-LN easier to train?
- Count the parameters of your model. Where are most of them?
- What is weight tying between `tok_emb` and `lm_head`?
- What would you change for RoPE? For a KV cache? For flash / memory-efficient attention?
- Expected loss at initialization? What does it mean if you see something very different?
