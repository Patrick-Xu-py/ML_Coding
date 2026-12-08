import torch
from torch import nn


class BatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """Normalize (N, C) or (N, C, L) using the statistics for the current mode."""
        raise NotImplementedError
