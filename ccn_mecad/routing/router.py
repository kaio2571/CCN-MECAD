"""Context-conditioned Top-K routing for functional clouds."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class RoutingOutput:
    scores: torch.Tensor
    probabilities: torch.Tensor
    indices: torch.Tensor
    weights: torch.Tensor
    load: torch.Tensor
    load_balance_loss: torch.Tensor


class DynamicNeuralRouter(nn.Module):
    """Selects a sparse set of clouds for every token position."""

    def __init__(
        self,
        d_model: int,
        state_dim: int,
        num_clouds: int,
        active_clouds: int,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if not 1 <= active_clouds <= num_clouds:
            raise ValueError("active_clouds must be between 1 and num_clouds")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")

        self.num_clouds = num_clouds
        self.active_clouds = active_clouds
        self.temperature = temperature
        router_hidden = max(32, d_model)
        self.network = nn.Sequential(
            nn.LayerNorm(d_model + state_dim),
            nn.Linear(d_model + state_dim, router_hidden),
            nn.GELU(),
            nn.Linear(router_hidden, num_clouds),
        )

    def forward(self, features: torch.Tensor, states: torch.Tensor) -> RoutingOutput:
        if features.ndim != 3 or states.ndim != 3:
            raise ValueError("features and states must have shape [batch, time, features]")
        if features.shape[:2] != states.shape[:2]:
            raise ValueError("features and states must have matching batch/time dimensions")

        batch_size, time_steps, _ = features.shape
        joined = torch.cat((features, states), dim=-1).reshape(-1, features.shape[-1] + states.shape[-1])
        scores = self.network(joined)
        probabilities = torch.softmax(scores / self.temperature, dim=-1)

        top_scores, indices = torch.topk(scores, k=self.active_clouds, dim=-1)
        weights = torch.softmax(top_scores / self.temperature, dim=-1)

        assignments = F.one_hot(indices, num_classes=self.num_clouds).to(probabilities.dtype)
        assignments = assignments.sum(dim=1)
        load = assignments.sum(dim=0) / max(1, assignments.shape[0] * self.active_clouds)
        importance = probabilities.mean(dim=0)
        load_balance_loss = self.num_clouds * torch.sum(importance * load)

        return RoutingOutput(
            scores=scores.reshape(batch_size, time_steps, self.num_clouds),
            probabilities=probabilities.reshape(batch_size, time_steps, self.num_clouds),
            indices=indices.reshape(batch_size, time_steps, self.active_clouds),
            weights=weights.reshape(batch_size, time_steps, self.active_clouds),
            load=load,
            load_balance_loss=load_balance_loss,
        )
