"""Bounded surprise-gated associative memory inspired by test-time memory research."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class AssociativeMemoryState:
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    write_position: int

    def detach(self) -> "AssociativeMemoryState":
        """Detach carried memory between independent training chunks when desired."""
        return AssociativeMemoryState(
            keys=self.keys.detach(),
            values=self.values.detach(),
            valid=self.valid.detach(),
            write_position=self.write_position,
        )


@dataclass
class AssociativeMemoryOutput:
    reads: torch.Tensor
    surprise: torch.Tensor
    final_state: AssociativeMemoryState


class SurpriseGatedAssociativeMemory(nn.Module):
    """Online key/value memory with bounded writes and surprise-gated updates.

    Memory is transient per sequence unless the caller explicitly carries the
    returned state into the next chunk. This is inspired by Titans-style
    adaptive memory, but is not an implementation of the Titans architecture.
    """

    def __init__(self, d_model: int, state_dim: int, slots: int) -> None:
        super().__init__()
        if slots <= 0:
            raise ValueError("slots must be positive")
        self.d_model = d_model
        self.state_dim = state_dim
        self.slots = slots
        joined_dim = d_model + state_dim
        self.query = nn.Linear(joined_dim, d_model, bias=False)
        self.key = nn.Linear(joined_dim, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.write_gate = nn.Linear(3 * d_model + state_dim + 1, 1)

    def initial_state(
        self, batch_size: int, reference: torch.Tensor
    ) -> AssociativeMemoryState:
        shape = (batch_size, self.slots, self.d_model)
        return AssociativeMemoryState(
            keys=reference.new_zeros(shape),
            values=reference.new_zeros(shape),
            valid=torch.zeros(
                batch_size, self.slots, dtype=torch.bool, device=reference.device
            ),
            write_position=0,
        )

    def forward(
        self,
        features: torch.Tensor,
        states: torch.Tensor,
        initial_state: AssociativeMemoryState | None = None,
    ) -> AssociativeMemoryOutput:
        if features.ndim != 3 or states.ndim != 3:
            raise ValueError("features and states must have shape [batch, time, features]")
        if features.shape[:2] != states.shape[:2]:
            raise ValueError("features and states must have matching batch/time dimensions")
        if features.shape[-1] != self.d_model or states.shape[-1] != self.state_dim:
            raise ValueError("features/states have incompatible feature dimensions")

        batch_size, time_steps, _ = features.shape
        memory = initial_state or self.initial_state(batch_size, features)
        expected = (batch_size, self.slots, self.d_model)
        if tuple(memory.keys.shape) != expected or tuple(memory.values.shape) != expected:
            raise ValueError(f"initial memory keys/values must have shape {expected}")
        if tuple(memory.valid.shape) != (batch_size, self.slots):
            raise ValueError("initial memory validity mask has an incompatible shape")
        if memory.keys.device != features.device or memory.values.device != features.device:
            raise ValueError("initial memory must be on the same device as features")

        keys, values, valid = memory.keys, memory.values, memory.valid
        reads: list[torch.Tensor] = []
        surprises: list[torch.Tensor] = []
        scale = self.d_model ** 0.5

        for step in range(time_steps):
            x = features[:, step, :]
            state = states[:, step, :]
            joined = torch.cat((x, state), dim=-1)
            query = self.query(joined)
            scores = torch.einsum("bd,bmd->bm", query, keys) / scale
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            attention = torch.softmax(scores, dim=-1) * valid.to(scores.dtype)
            attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            retrieved = torch.einsum("bm,bmd->bd", attention, values)

            error = (x - retrieved).pow(2).mean(dim=-1, keepdim=True).sqrt()
            surprise = error / (error + 1.0)
            gate_input = torch.cat((x, state, retrieved, x - retrieved, surprise), dim=-1)
            write_strength = torch.sigmoid(self.write_gate(gate_input)) * surprise

            slot_index = (memory.write_position + step) % self.slots
            selector = F.one_hot(
                torch.full((batch_size,), slot_index, device=features.device),
                num_classes=self.slots,
            ).to(features.dtype).unsqueeze(-1)
            update = selector * write_strength.unsqueeze(1)
            new_key = self.key(joined).unsqueeze(1)
            new_value = self.value(x).unsqueeze(1)
            keys = keys * (1.0 - update) + new_key * update
            values = values * (1.0 - update) + new_value * update
            valid = valid | selector.squeeze(-1).to(torch.bool)

            reads.append(retrieved)
            surprises.append(surprise.squeeze(-1))

        return AssociativeMemoryOutput(
            reads=torch.stack(reads, dim=1),
            surprise=torch.stack(surprises, dim=1),
            final_state=AssociativeMemoryState(
                keys=keys,
                values=values,
                valid=valid,
                write_position=(memory.write_position + time_steps) % self.slots,
            ),
        )
