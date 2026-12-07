"""Reference solution: 09 · PyTorch drills."""
import torch
import torch.nn.functional as F


def causal_mask(T):
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def gather_label_logprobs(logits, targets):
    logp = F.log_softmax(logits, dim=-1)                                   # (B, T, V)
    return logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)    # (B, T)


def masked_mean_pool(h, attention_mask):
    m = attention_mask.unsqueeze(-1).to(h.dtype)          # (B, T, 1)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def cosine_sim_matrix(a, b):
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T


def pad_batch(seqs, pad_id=0):
    lengths = torch.tensor([len(s) for s in seqs])
    T = int(lengths.max())
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
    mask = torch.arange(T)[None, :] < lengths[:, None]    # from lengths, not from ids != pad_id
    return ids, mask


def train_step(model, x, y, optimizer, loss_fn):
    optimizer.zero_grad()            # gradients accumulate in PyTorch
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()
