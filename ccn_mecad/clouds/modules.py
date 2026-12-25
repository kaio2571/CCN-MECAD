"""Specialized cloud transformations with a common token-level interface."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LinguisticCloud(nn.Module):
    """Feature transformation suited to local sequence/token representations."""

    def __init__(self, d_model: int, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, hidden_dim)
        self.state_gate = nn.Linear(state_dim, hidden_dim)
        self.down = nn.Linear(hidden_dim, d_model)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor, memory_context: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden = F.gelu(self.up(x)) * torch.sigmoid(self.state_gate(state))
        return self.down(hidden)


class ConceptualCloud(nn.Module):
    """Multiplicative feature interactions conditioned by contextual state."""

    def __init__(self, d_model: int, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.left = nn.Linear(d_model, hidden_dim, bias=False)
        self.right = nn.Linear(d_model, hidden_dim)
        self.state_gate = nn.Linear(state_dim, hidden_dim)
        self.down = nn.Linear(hidden_dim, d_model)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor, memory_context: torch.Tensor | None = None
    ) -> torch.Tensor:
        interaction = self.left(x) * torch.sigmoid(self.right(x) + self.state_gate(state))
        return self.down(F.gelu(interaction))


class PlanningCloud(nn.Module):
    """State-conditioned transformation for ordered, goal-sensitive features."""

    def __init__(self, d_model: int, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(d_model, hidden_dim)
        self.state_projection = nn.Linear(state_dim, hidden_dim)
        self.update_gate = nn.Linear(d_model + state_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, d_model)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor, memory_context: torch.Tensor | None = None
    ) -> torch.Tensor:
        joined = torch.cat((x, state), dim=-1)
        candidate = F.gelu(self.input_projection(x) + self.state_projection(state))
        gate = torch.sigmoid(self.update_gate(joined))
        return self.output_projection(candidate * gate)


class MemoryCloud(nn.Module):
    """Memory reader combining learned semantic slots and online associative reads."""

    def __init__(
        self,
        d_model: int,
        state_dim: int,
        memory_slots: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.keys = nn.Parameter(torch.empty(memory_slots, d_model))
        self.values = nn.Parameter(torch.empty(memory_slots, d_model))
        self.query = nn.Linear(d_model + state_dim, d_model)
        self.output = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.keys)
        nn.init.xavier_uniform_(self.values)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor, memory_context: torch.Tensor | None = None
    ) -> torch.Tensor:
        query = self.query(torch.cat((x, state), dim=-1))
        attention = torch.softmax(query @ self.keys.t() / math.sqrt(self.d_model), dim=-1)
        retrieved = attention @ self.values
        if memory_context is not None:
            retrieved = retrieved + memory_context
        return self.output(retrieved)


def build_clouds(
    d_model: int,
    state_dim: int,
    hidden_dim: int,
    memory_slots: int,
) -> nn.ModuleList:
    """Create the four initial functional clouds in stable routing order."""
    return nn.ModuleList(
        [
            LinguisticCloud(d_model, state_dim, hidden_dim),
            ConceptualCloud(d_model, state_dim, hidden_dim),
            PlanningCloud(d_model, state_dim, hidden_dim),
            MemoryCloud(d_model, state_dim, memory_slots),
        ]
    )
