"""Recurrent context-aware routing with Top-K and Expert Choice strategies."""
from __future__ import annotations

import math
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
    assignment_mask: torch.Tensor
    assignment_weights: torch.Tensor
    load: torch.Tensor
    load_balance_loss: torch.Tensor
    z_loss: torch.Tensor
    final_state: torch.Tensor


class DynamicNeuralRouter(nn.Module):
    """Routes sequence tokens using both contextual state and routing history.

    The recurrent router is inspired by layerwise recurrent routing, adapted here
    across sequence positions. Expert Choice is an experimental alternative:
    each cloud selects a capacity-limited set of tokens.
    """

    def __init__(
        self,
        d_model: int,
        state_dim: int,
        num_clouds: int,
        active_clouds: int,
        temperature: float = 1.0,
        router_state_dim: int = 64,
        strategy: str = "top_k",
        use_context: bool = True,
        capacity_factor: float = 1.25,
    ) -> None:
        super().__init__()
        if not 1 <= active_clouds <= num_clouds:
            raise ValueError("active_clouds must be between 1 and num_clouds")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if router_state_dim <= 0:
            raise ValueError("router_state_dim must be positive")
        if strategy not in {"top_k", "expert_choice"}:
            raise ValueError("strategy must be 'top_k' or 'expert_choice'")
        if capacity_factor <= 0:
            raise ValueError("capacity_factor must be positive")

        self.d_model = d_model
        self.state_dim = state_dim
        self.num_clouds = num_clouds
        self.active_clouds = active_clouds
        self.temperature = temperature
        self.strategy = strategy
        self.use_context = use_context
        self.capacity_factor = capacity_factor
        self.router_state_dim = router_state_dim

        self.recurrent = nn.GRUCell(d_model + state_dim, router_state_dim)
        router_hidden = max(32, d_model)
        self.network = nn.Sequential(
            nn.LayerNorm(d_model + state_dim + router_state_dim),
            nn.Linear(d_model + state_dim + router_state_dim, router_hidden),
            nn.GELU(),
            nn.Linear(router_hidden, num_clouds),
        )

    def forward(
        self,
        features: torch.Tensor,
        states: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> RoutingOutput:
        if features.ndim != 3 or states.ndim != 3:
            raise ValueError("features and states must have shape [batch, time, features]")
        if features.shape[:2] != states.shape[:2]:
            raise ValueError("features and states must have matching batch/time dimensions")
        if features.shape[-1] != self.d_model or states.shape[-1] != self.state_dim:
            raise ValueError("features/states have incompatible feature dimensions")

        batch_size, time_steps, _ = features.shape
        expected_state = (batch_size, self.router_state_dim)
        if initial_state is None:
            recurrent_state = features.new_zeros(expected_state)
        else:
            if tuple(initial_state.shape) != expected_state:
                raise ValueError(f"initial router state must have shape {expected_state}")
            recurrent_state = initial_state

        score_steps: list[torch.Tensor] = []
        contextual_input = states if self.use_context else torch.zeros_like(states)
        for step in range(time_steps):
            router_input = torch.cat(
                (features[:, step, :], contextual_input[:, step, :]), dim=-1
            )
            recurrent_state = self.recurrent(router_input, recurrent_state)
            decision_input = torch.cat(
                (router_input, recurrent_state), dim=-1
            )
            score_steps.append(self.network(decision_input))

        scores = torch.stack(score_steps, dim=1)
        flat_scores = scores.reshape(-1, self.num_clouds)
        probabilities = torch.softmax(flat_scores / self.temperature, dim=-1)
        top_scores, indices = torch.topk(
            flat_scores, k=self.active_clouds, dim=-1
        )
        top_weights = torch.softmax(top_scores / self.temperature, dim=-1)

        if self.strategy == "top_k":
            assignment_mask = F.one_hot(
                indices, num_classes=self.num_clouds
            ).sum(dim=1).to(torch.bool)
            assignment_weights = torch.zeros_like(flat_scores).scatter(
                dim=1, index=indices, src=top_weights
            )
        else:
            token_count = flat_scores.shape[0]
            capacity = max(
                1,
                min(
                    token_count,
                    math.ceil(
                        token_count
                        * self.active_clouds
                        / self.num_clouds
                        * self.capacity_factor
                    ),
                ),
            )
            assignment_mask = torch.zeros_like(flat_scores, dtype=torch.bool)
            for cloud_index in range(self.num_clouds):
                selected_tokens = torch.topk(
                    flat_scores[:, cloud_index], k=capacity, dim=0
                ).indices
                assignment_mask[selected_tokens, cloud_index] = True

            masked_scores = flat_scores.masked_fill(
                ~assignment_mask, torch.finfo(flat_scores.dtype).min
            )
            has_assignment = assignment_mask.any(dim=-1, keepdim=True)
            safe_scores = torch.where(
                has_assignment, masked_scores, torch.zeros_like(masked_scores)
            )
            assignment_weights = torch.softmax(
                safe_scores / self.temperature, dim=-1
            ) * assignment_mask.to(flat_scores.dtype)

        assignment_count = assignment_mask.to(flat_scores.dtype).sum()
        load = assignment_mask.to(flat_scores.dtype).sum(dim=0) / assignment_count.clamp_min(1.0)
        importance = probabilities.mean(dim=0)
        load_balance_loss = self.num_clouds * torch.sum(importance * load)
        z_loss = torch.logsumexp(flat_scores, dim=-1).square().mean()

        return RoutingOutput(
            scores=scores,
            probabilities=probabilities.reshape(batch_size, time_steps, self.num_clouds),
            indices=indices.reshape(batch_size, time_steps, self.active_clouds),
            weights=top_weights.reshape(batch_size, time_steps, self.active_clouds),
            assignment_mask=assignment_mask.reshape(
                batch_size, time_steps, self.num_clouds
            ),
            assignment_weights=assignment_weights.reshape(
                batch_size, time_steps, self.num_clouds
            ),
            load=load,
            load_balance_loss=load_balance_loss,
            z_loss=z_loss,
            final_state=recurrent_state,
        )
