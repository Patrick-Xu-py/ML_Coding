"""09 · PyTorch drills -- see problem.md."""
import torch
import torch.nn.functional as F


def causal_mask(T):
    """-> (T, T) bool, True where i may attend to j (j <= i)."""
    raise NotImplementedError


def gather_label_logprobs(logits, targets):
    """logits (B, T, V), targets (B, T) long -> (B, T) log p(target)."""
    raise NotImplementedError


def masked_mean_pool(h, attention_mask):
    """h (B, T, D), attention_mask (B, T) 0/1 -> (B, D) mean over real tokens."""
    raise NotImplementedError


def cosine_sim_matrix(a, b):
    """(N, D), (M, D) -> (N, M)."""
    raise NotImplementedError


def pad_batch(seqs, pad_id=0):
    """list of 1-D LongTensors -> (ids (B, T_max) long, mask (B, T_max) bool)."""
    raise NotImplementedError


def train_step(model, x, y, optimizer, loss_fn):
    """One optimization step on the batch (x, y). Returns the loss as a Python float."""
    raise NotImplementedError
