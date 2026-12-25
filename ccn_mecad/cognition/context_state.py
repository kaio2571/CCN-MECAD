"""Recurrent contextual state updated from left to right through a sequence."""
from __future__ import annotations

import torch
from torch import nn


class ContextStateNetwork(nn.Module):
    """Produces a contextual state for every sequence position.

    The state is a learned computational summary. It is not an emotion label
    and does not imply subjective experience.
    """

    def __init__(self, input_dim: int, state_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.state_dim = state_dim
        self.cell = nn.GRUCell(input_dim, state_dim)

    def forward(
        self,
        sequence: torch.Tensor,
        initial_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sequence.ndim != 3:
            raise ValueError("sequence must have shape [batch, time, features]")
        batch_size, time_steps, feature_dim = sequence.shape
        if time_steps == 0:
            raise ValueError("sequence must contain at least one time step")
        if feature_dim != self.input_dim:
            raise ValueError(
                f"Expected input feature dimension {self.input_dim}, got {feature_dim}"
            )

        if initial_state is None:
            state = sequence.new_zeros(batch_size, self.state_dim)
        else:
            expected = (batch_size, self.state_dim)
            if tuple(initial_state.shape) != expected:
                raise ValueError(f"initial_state must have shape {expected}")
            state = initial_state

        states: list[torch.Tensor] = []
        for step in range(time_steps):
            state = self.cell(sequence[:, step, :], state)
            states.append(state)

        return torch.stack(states, dim=1), state
