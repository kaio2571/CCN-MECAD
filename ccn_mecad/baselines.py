"""Reference baselines for controlled CCN-MECAD comparisons."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ccn_mecad.clouds.modules import build_clouds
from ccn_mecad.cognition.context_state import ContextStateNetwork
from ccn_mecad.config import ModelConfig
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
    """Parameter-identical control that computes every cloud for every token.

    It preserves the exact same Top-K indices and weights as CCN-MECAD, but
    evaluates every cloud before gathering only the selected outputs. Therefore
    the mathematical function and trainable parameter count match; the intended
    difference is the amount of cloud computation actually executed.
    """

    def forward(
        self,
        input_ids: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_hidden_states: bool = False,
    ) -> CCNOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonzero_time]")

        batch_size, time_steps = input_ids.shape
        embedded = self.token_embedding(input_ids.long())
        shared = self.shared_substrate(embedded)
        state_sequence, final_state = self.context_state(shared, initial_state)
        routing = self.router(shared, state_sequence)

        d_model = shared.shape[-1]
        flat_shared = shared.reshape(-1, d_model)
        flat_states = state_sequence.reshape(-1, self.config.context_state_dim)

        # Dense control: all cloud forwards run on all token rows.
        cloud_outputs = [cloud(flat_shared, flat_states) for cloud in self.clouds]
        stacked = torch.stack(cloud_outputs, dim=1)

        # Preserve the sparse model's exact Top-K selection and normalized weights.
        indices = routing.indices.reshape(-1, self.config.active_clouds)
        weights = routing.weights.reshape(-1, self.config.active_clouds)
        gather_indices = indices.unsqueeze(-1).expand(-1, -1, d_model)
        selected_outputs = stacked.gather(dim=1, index=gather_indices)
        mixed = (selected_outputs * weights.unsqueeze(-1)).sum(dim=1)
        mixed = mixed.reshape(batch_size, time_steps, d_model)

        integrated = self.integration_norm(shared + self.integration(mixed))
        summary = torch.cat((integrated[:, -1, :], final_state), dim=-1)
        logits = self.classifier(torch.tanh(self.summary(summary)))

        from ccn_mecad.model import CLOUD_NAMES

        return CCNOutput(
            logits=logits,
            final_state=final_state,
            routing=routing,
            active_clouds=CLOUD_NAMES,
            hidden_states=integrated if return_hidden_states else None,
        )


class IndependentCloudBaseline(nn.Module):
    """Sparse clouds without a shared feature substrate (not parameter matched)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_clouds != 4:
            raise ValueError("The M1 independent-cloud baseline expects four clouds")
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.context_state = ContextStateNetwork(config.d_model, config.context_state_dim)
        self.router = DynamicNeuralRouter(
            d_model=config.d_model,
            state_dim=config.context_state_dim,
            num_clouds=config.num_clouds,
            active_clouds=config.active_clouds,
            temperature=config.router_temperature,
        )
        self.clouds = build_clouds(
            d_model=config.d_model,
            state_dim=config.context_state_dim,
            hidden_dim=config.cloud_hidden_dim,
            memory_slots=config.memory_slots,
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
    ) -> CCNOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonzero_time]")

        base = self.embedding(input_ids.long())
        states, final_state = self.context_state(base, initial_state)
        routing = self.router(base, states)

        batch_size, time_steps, d_model = base.shape
        flat_base = base.reshape(-1, d_model)
        flat_states = states.reshape(-1, self.config.context_state_dim)
        flat_indices = routing.indices.reshape(-1, self.config.active_clouds)
        flat_weights = routing.weights.reshape(-1, self.config.active_clouds)
        mixed = torch.zeros_like(flat_base)
        active_indices: list[int] = []

        for cloud_index, cloud in enumerate(self.clouds):
            selected = flat_indices == cloud_index
            positions = selected.any(dim=-1).nonzero(as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            weights = (
                flat_weights.index_select(0, positions)
                * selected.index_select(0, positions).to(flat_weights.dtype)
            ).sum(dim=-1)
            values = cloud(
                flat_base.index_select(0, positions),
                flat_states.index_select(0, positions),
            )
            mixed = mixed.index_add(0, positions, values * weights.unsqueeze(-1))
            active_indices.append(cloud_index)

        mixed = mixed.reshape(batch_size, time_steps, d_model)
        integrated = self.integration_norm(base + self.integration(mixed))
        summary = torch.cat((integrated[:, -1, :], final_state), dim=-1)
        logits = self.classifier(torch.tanh(self.summary(summary)))

        from ccn_mecad.model import CLOUD_NAMES

        return CCNOutput(
            logits=logits,
            final_state=final_state,
            routing=routing,
            active_clouds=tuple(CLOUD_NAMES[index] for index in active_indices),
            hidden_states=integrated,
        )

    @staticmethod
    def classification_loss(
        output: CCNOutput,
        targets: torch.Tensor,
        load_balance_weight: float = 0.01,
    ) -> torch.Tensor:
        return nn.functional.cross_entropy(output.logits, targets) + (
            load_balance_weight * output.routing.load_balance_loss
        )
