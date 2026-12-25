"""Shared neural operations evaluated once before cloud dispatch."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SharedNeuralSubstrate(nn.Module):
    """A single shared transformation whose output is consumed by all clouds.

    The module is owned only by the top-level model. Cloud modules receive its
    output as a tensor, so shared parameters are not accidentally registered or
    copied once per cloud.
    """

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.up = nn.Linear(d_model, hidden_dim)
        self.down = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.down(F.gelu(self.up(self.norm(x))))
        return x + self.dropout(update)
