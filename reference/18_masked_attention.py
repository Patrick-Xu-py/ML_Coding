import numpy as np


def causal_mask(valid):
    positions = np.arange(valid.shape[1])
    past_or_present = positions[:, None] >= positions[None, :]
    return valid[:, :, None] & valid[:, None, :] & past_or_present


def masked_attention(scores, values, allowed):
    visible = allowed[:, None, :, :]
    logits = np.where(visible, scores, -np.inf)
    peak = np.where(visible.any(axis=-1, keepdims=True), logits.max(axis=-1, keepdims=True), 0)
    exp_scores = np.exp(logits - peak)
    total = exp_scores.sum(axis=-1, keepdims=True)
    weights = exp_scores / np.where(total > 0, total, 1)
    return weights @ values, weights


PREDICTIONS = {
    "row_sums": (0.5, 1.0),
    "mask_index": (1, 2, 3),
    "context_delta": (0, 6, 4, 3),
}


def packed_mask(doc_ids):
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    return causal_mask(doc_ids >= 0) & same_doc
