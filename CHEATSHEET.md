# NumPy / PyTorch cheat sheet

For when you know the concept and have forgotten the API. Look things up here while you
practice; the aim is to stop needing it.

## 1. Write the shapes first

Put the shape in a comment before you write each line. Most bugs show up right there.

```python
X        # (N, D)
W        # (D, K)
logits = X @ W               # (N, K)
```

## 2. NumPy

### axis and keepdims
`axis` is the dimension that **disappears**. If you will combine the result with the
original array afterwards, add `keepdims=True`.

```python
X.sum(axis=0)                    # (N, D) -> (D,)     sum of each column
X.sum(axis=1)                    # (N, D) -> (N,)     sum of each row
X.max(axis=1, keepdims=True)     # (N, D) -> (N, 1)   can be subtracted from X directly
X / np.linalg.norm(X, axis=1, keepdims=True)          # row-normalize
```

### Broadcasting
Shapes are aligned from the **last** dimension backwards; each pair of dimensions must be
equal or one of them must be 1. Use `None` to insert a dimension of length 1.

```python
a[:, None]                       # (N,)  -> (N, 1)
a[None, :]                       # (N,)  -> (1, N)
A[:, None, :] - B[None, :, :]    # (N,1,D) - (1,M,D) -> (N, M, D)   all pairwise differences
```

Pairwise squared distances without the (N, M, D) intermediate:

```python
d2 = (A**2).sum(1)[:, None] - 2 * A @ B.T + (B**2).sum(1)[None, :]    # (N, M)
```

### Indexing

```python
P[np.arange(N), y]               # (N,)  element y[i] of row i: probability of the label
X[mask]                          # boolean indexing, mask is (N,)
X[idx]                           # integer-array indexing, idx is (B,) -> (B, D)
out[np.arange(N), y] = 1.0       # the same pattern assigns (one-hot)
np.where(cond, a, b)             # element-wise ternary. Both a and b are always evaluated
np.take_along_axis(S, idx, axis=1)   # per-row gather: S (N, M), idx (N, k) -> (N, k)
```

### Sorting and top-k

```python
np.argsort(-s)[:k]                         # k largest, O(M log M)
part = np.argpartition(-s, k - 1)[:k]      # k largest, O(M), but unordered among themselves
part[np.argsort(-s[part])]                 # then sort just those k
np.argmax(X, axis=1)                       # (N,)
np.unique(a, return_counts=True)           # distinct values + counts
np.bincount(labels, minlength=K)           # how many items per class
np.add.at(sums, labels, X)                 # scatter-add the rows of X into sums by label
```

### Numerical stability

```python
z = x - x.max(axis=-1, keepdims=True); p = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)   # softmax
lse = m + np.log(np.exp(x - m).sum(axis=-1, keepdims=True))     # logsumexp, m = x.max(...)
np.log1p(np.exp(-np.abs(z)))                                    # log(1 + e^{-|z|}), cannot overflow
np.maximum(norm, 1e-12)                                         # guard a division against 0
```

### Random numbers and mini-batches

```python
rng = np.random.default_rng(seed)
rng.normal(size=(N, D)); rng.integers(0, K, size=N); rng.permutation(N)
rng.choice(N, size=k, replace=False)       # k distinct indices
perm = rng.permutation(N)
for i in range(0, N, batch_size):
    idx = perm[i:i + batch_size]
    xb, yb = X[idx], y[idx]
```

### Matrix-gradient rules
For `Y = X @ W` with `dY` known (same shape as Y):

```python
dW = X.T @ dY          # same shape as W
dX = dY @ W.T          # same shape as X
db = dY.sum(axis=0)    # a bias gradient is the sum over the batch dimension
```

Softmax + cross-entropy (mean), gradient w.r.t. logits: `(softmax - one_hot) / N`.
Sigmoid + BCE (mean), gradient w.r.t. the logit: `(sigmoid(z) - y) / N`.
ReLU: `dz = dh * (z > 0)`.

## 3. PyTorch

### Shape operations

```python
x.view(B, T, H, D // H)              # reshape; needs contiguous memory
x.reshape(...)                       # same, copies if it has to
x.transpose(1, 2)                    # swap two dims (call .contiguous() before a later view)
x.permute(0, 2, 1, 3)                # arbitrary reordering of dims
x.unsqueeze(-1); x.squeeze(-1)       # add / remove a dim of length 1
torch.cat([a, b], dim=0)             # join along an existing dim
torch.stack([a, b], dim=0)           # join along a new dim
k.transpose(-2, -1)                  # "batched transpose", works with any leading dims (not .T)
```

### Functions you will reach for

```python
F.softmax(x, dim=-1); F.log_softmax(x, dim=-1)
F.cross_entropy(logits, targets)                  # logits (N, C) unnormalized, targets (N,) long
F.cross_entropy(logits.view(-1, V), targets.view(-1))     # language model: flatten (B, T, V) first
F.normalize(x, dim=-1)                            # L2-normalize
logp.gather(-1, idx.unsqueeze(-1)).squeeze(-1)    # pick entry idx at each position: (B,T,V),(B,T) -> (B,T)
scores.masked_fill(~mask, float("-inf"))          # -inf where mask is False (returns a new tensor)
torch.tril(torch.ones(T, T, dtype=torch.bool))    # causal mask: True on and below the diagonal
torch.topk(x, k, dim=-1)                          # .values, .indices, already sorted
torch.sort(x, descending=True, dim=-1)            # (values, indices)
torch.multinomial(probs, num_samples=1)           # sample by probability -> (B, 1)
torch.arange(T, device=x.device)                  # new tensors must follow the input's device
x.argmax(dim=-1); x.cumsum(dim=-1); x.clamp(min=1.0)
```

### nn.Module skeleton

```python
class Model(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()                         # forgetting this raises an error
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.layers = nn.ModuleList([...])         # a collection of submodules must be a ModuleList, not a list

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))
```

Common layers: `nn.Linear(in, out)`, `nn.Embedding(num, dim)`, `nn.LayerNorm(dim)`,
`nn.GELU()`, `nn.Dropout(p)`, `nn.Sequential(...)`.

### Training loop

```python
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for x, y in loader:
    opt.zero_grad()                    # gradients accumulate; clear them every step
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    running = loss.item()              # a Python float; do not hoard tensors

model.eval()
with torch.no_grad():                  # inference: no graph is built
    pred = model(x).argmax(dim=-1)
```

### Shape flow of attention

```python
B, T, D = x.shape; H = n_heads; dh = D // H
q = q_proj(x).view(B, T, H, dh).transpose(1, 2)          # (B, H, T, dh)
att = q @ k.transpose(-2, -1) / math.sqrt(dh)            # (B, H, T, T)
att = att.masked_fill(~mask, float("-inf")).softmax(-1)  # mask must broadcast to (B, H, T, T)
out = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
```

## 4. The usual bugs

| Symptom | Usually |
|---|---|
| NaN in the result | Division by 0 (empty cluster, zero vector, empty mask); `log(0)`; `exp` overflow; a whole row masked to `-inf` |
| Right shape, wrong values | Wrong `axis` / `dim`; broadcasting matched the wrong dims (`(N,)` minus `(N, 1)` gives `(N, N)`) |
| Gradient off by a constant factor | Mean vs sum; `/ N` missing or applied twice |
| Loss does not go down | Missing `zero_grad`; bias never updated; residual connection dropped; learning rate |
| `view` raises | No `.contiguous()` after `transpose` |
| Parameters are not trained | Submodules kept in a plain list; missing `super().__init__()` |
| The input changed silently | In-place ops (`-=`, `x[...] =`, `masked_fill_` with the underscore); needed `.copy()` / `.clone()` |
