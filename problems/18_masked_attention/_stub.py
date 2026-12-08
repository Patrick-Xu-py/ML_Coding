import numpy as np


def causal_mask(valid):
    """(B, T) -> (B, T, T). True means the query may read the key."""
    raise NotImplementedError


def masked_attention(scores, values, allowed):
    """Return (context, weights). Normalize each query over its visible keys."""
    raise NotImplementedError


PREDICTIONS = {
    "row_sums": ...,       # Pair of sums: softmax-then-zero, correct masking
    "mask_index": ...,     # Three indices into the unexpanded mask
    "context_delta": ...,  # Change in context at each of four positions
}


def packed_mask(doc_ids):
    """(B, T) -> (B, T, T). Each query stays within its own document."""
    raise NotImplementedError
