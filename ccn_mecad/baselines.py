"""Reference baselines for controlled CCN-MECAD comparisons."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ccn_mecad.clouds.modules import build_clouds
from ccn_mecad.cognition.context_state import ContextStateNetwork
from ccn_mecad.config import ModelConfig
from ccn_mecad.memory.associative import (
    AssociativeMemoryState,
    SurpriseGatedAssociativeMemory,
)
from ccn_mecad.model import CCNOutput, CCNMECAD
from ccn_mecad.routing.router import DynamicNeuralRouter


@dataclass
class DenseBaselineOutput:
    logits: torch.Tensor
    final_state: torch.Tensor


class DenseSequenceBaseline(nn.Module):
    """Dense recurrent reference without sparse routing or cloud dispatch."""

    def __init__(self, config: ModelConfig, recurrent_layers: int = 4) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.backbone = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=recurrent_layers,
            batch_first=True,
            dropout=config.dropout if recurrent_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> DenseBaselineOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonzero_time]")
        sequence, hidden = self.backbone(self.embedding(input_ids.long()))
        return DenseBaselineOutput(
            logits=self.classifier(sequence[:, -1, :]),
            final_state=hidden[-1],
        )

    @staticmethod
    def classification_loss(output: DenseBaselineOutput, targets: torch.Tensor) -> torch.Tensor:
        return nn.functional.cross_entropy(output.logits, targets)


class DenseAllCloudsBaseline(CCNMECAD):
    """Parameter-matched dense execution control for either routing strategy.

    Every cloud is evaluated for every token, then multiplied by the exact same
    assignment mask/weights used by the sparse model. The result must match the
    sparse model numerically in evaluation mode.
    """

    def forward(
        self,
        input_ids: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        initial_router_state: torch.Tensor | None = None,
        initial_memory_state: AssociativeMemoryState | None = None,
    ) -> CCNOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonzero_time]")

        batch_size, time_steps = input_ids.shape
        embedded = self.token_embedding(input_ids.long())
        shared = self.shared_substrate(embedded)
        state_sequence, final_state = self.context_state(shared, initial_state)
        routing = self.router(shared, state_sequence, initial_router_state)
        if self.adaptive_memory is not None:
            memory_output = self.adaptive_memory(
                shared, state_sequence, initial_memory_state
            )
            memory_context = memory_output.reads
            final_memory_state = memory_output.final_state
            memory_surprise = memory_output.surprise
        else:
            memory_context = torch.zeros_like(shared)
            final_memory_state = initial_memory_state
            memory_surprise = None

        d_model = shared.shape[-1]
        flat_shared = shared.reshape(-1, d_model)
        flat_states = state_sequence.reshape(-1, self.config.context_state_dim)
        flat_memory = memory_context.reshape(-1, d_model)
        cloud_outputs = []
        for cloud_index, cloud in enumerate(self.clouds):
            if cloud_index == 3:
                cloud_outputs.append(cloud(flat_shared, flat_states, flat_memory))
            else:
                cloud_outputs.append(cloud(flat_shared, flat_states))
        stacked = torch.stack(cloud_outputs, dim=1)
        assignment_weights = routing.assignment_weights.reshape(
            -1, self.config.num_clouds
        )
        mixed = (stacked * assignment_weights.unsqueeze(-1)).sum(dim=1)
        mixed = mixed.reshape(batch_size, time_steps, d_model)

        integrated = self.integration_norm(shared + self.integration(mixed))
        summary = torch.cat((integrated[:, -1, :], final_state), dim=-1)
        logits = self.classifier(torch.tanh(self.summary(summary)))
        return CCNOutput(
            logits=logits,
            final_state=final_state,
            routing=routing,
            active_clouds=tuple(
                name for index, name in enumerate(("linguistic", "conceptual", "planning", "memory"))
                if bool(routing.assignment_mask[..., index].any())
            ),
            hidden_states=integrated if return_hidden_states else None,
            final_memory_state=final_memory_state,
            memory_surprise=memory_surprise,
        )


class IndependentCloudBaseline(nn.Module):
    """Sparse clouds without a shared feature substrate (not parameter matched)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_clouds != 4:
            raise ValueError("The independent-cloud baseline expects four clouds")
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.context_state = ContextStateNetwork(config.d_model, config.context_state_dim)
        self.router = DynamicNeuralRouter(
            d_model=config.d_model,
            state_dim=config.context_state_dim,
            num_clouds=config.num_clouds,
            active_clouds=config.active_clouds,
            temperature=config.router_temperature,
            router_state_dim=config.router_state_dim,
            strategy=config.router_strategy,
            use_context=config.router_use_context,
            capacity_factor=config.expert_choice_capacity_factor,
        )
        self.clouds = build_clouds(
            d_model=config.d_model,
            state_dim=config.context_state_dim,
            hidden_dim=config.cloud_hidden_dim,
            memory_slots=config.memory_slots,
        )
        self.adaptive_memory = (
            SurpriseGatedAssociativeMemory(
                config.d_model, config.context_state_dim, config.memory_slots
            )
            if config.adaptive_memory_enabled else None
        )
        self.integration_norm = nn.LayerNorm(config.d_model)
        self.integration = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.summary = nn.Linear(config.d_model + config.context_state_dim, config.d_model)
        self.classifier = nn.Linear(config.d_model, config.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        initial_router_state: torch.Tensor | None = None,
        initial_memory_state: AssociativeMemoryState | None = None,
    ) -> CCNOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonzero_time]")

        base = self.embedding(input_ids.long())
        states, final_state = self.context_state(base, initial_state)
        routing = self.router(base, states, initial_router_state)
        if self.adaptive_memory is not None:
            memory_output = self.adaptive_memory(base, states, initial_memory_state)
            memory_context = memory_output.reads
            final_memory_state = memory_output.final_state
            memory_surprise = memory_output.surprise
        else:
            memory_context = torch.zeros_like(base)
            final_memory_state = initial_memory_state
            memory_surprise = None

        batch_size, time_steps, d_model = base.shape
        flat_base = base.reshape(-1, d_model)
        flat_states = states.reshape(-1, self.config.context_state_dim)
        flat_memory = memory_context.reshape(-1, d_model)
        flat_assignments = routing.assignment_mask.reshape(-1, self.config.num_clouds)
        flat_weights = routing.assignment_weights.reshape(-1, self.config.num_clouds)
        mixed = torch.zeros_like(flat_base)
        active_indices: list[int] = []

        for cloud_index, cloud in enumerate(self.clouds):
            positions = flat_assignments[:, cloud_index].nonzero(as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            cloud_input = flat_base.index_select(0, positions)
            cloud_state = flat_states.index_select(0, positions)
            if cloud_index == 3:
                cloud_memory = flat_memory.index_select(0, positions)
                values = cloud(cloud_input, cloud_state, cloud_memory)
            else:
                values = cloud(cloud_input, cloud_state)
            weights = flat_weights.index_select(0, positions)[:, cloud_index]
            mixed = mixed.index_add(0, positions, values * weights.unsqueeze(-1))
            active_indices.append(cloud_index)

        mixed = mixed.reshape(batch_size, time_steps, d_model)
        integrated = self.integration_norm(base + self.integration(mixed))
        summary = torch.cat((integrated[:, -1, :], final_state), dim=-1)
        logits = self.classifier(torch.tanh(self.summary(summary)))
        cloud_names = ("linguistic", "conceptual", "planning", "memory")
        return CCNOutput(
            logits=logits,
            final_state=final_state,
            routing=routing,
            active_clouds=tuple(cloud_names[index] for index in active_indices),
            hidden_states=integrated,
            final_memory_state=final_memory_state,
            memory_surprise=memory_surprise,
        )

    @staticmethod
    def classification_loss(
        output: CCNOutput,
        targets: torch.Tensor,
        load_balance_weight: float = 0.01,
        router_z_loss_weight: float = 0.001,
    ) -> torch.Tensor:
        return nn.functional.cross_entropy(output.logits, targets) + (
            load_balance_weight * output.routing.load_balance_loss
        ) + (router_z_loss_weight * output.routing.z_loss)
