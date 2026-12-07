# 09 · PyTorch drills
<!-- lib: torch | minutes: 20 | level: 1 -->

Same idea as problem 00, for PyTorch: six small pieces that appear inside almost every
LLM / retrieval coding question. No Python loops over batch elements (except `pad_batch`).

| # | function | what it does |
|---|---|---|
| 1 | `causal_mask(T)` | `(T, T)` bool tensor, `True` where position `i` may attend to position `j` (`j <= i`). |
| 2 | `gather_label_logprobs(logits, targets)` | `logits` `(B, T, V)`, `targets` `(B, T)` → `(B, T)` log-probability of each target token. |
| 3 | `masked_mean_pool(h, attention_mask)` | `h` `(B, T, D)`, `attention_mask` `(B, T)` of 0/1 → `(B, D)` mean over real tokens (how sentence embeddings are usually pooled). A row with no real token gives zeros. |
| 4 | `cosine_sim_matrix(a, b)` | `(N, D)`, `(M, D)` → `(N, M)` cosine similarities. |
| 5 | `pad_batch(seqs, pad_id=0)` | list of 1-D `LongTensor`s of different lengths → `(ids, mask)`: `ids` `(B, T_max)` right-padded with `pad_id`, `mask` `(B, T_max)` bool, `True` on real tokens. |
| 6 | `train_step(model, x, y, optimizer, loss_fn)` | one optimization step; returns the loss as a Python `float`. |

`CHEATSHEET.md` has the PyTorch idioms (`gather`, `masked_fill`, `unsqueeze`, the training-step skeleton).
