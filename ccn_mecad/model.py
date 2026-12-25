"""Integrated CCN-MECAD model: shared substrate, recurrent state, sparse clouds."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ccn_mecad.clouds.modules import build_clouds
from ccn_mecad.cognition.context_state import ContextStateNetwork
from ccn_mecad.config import ModelConfig
from ccn_mecad.core.shared_substrate import SharedNeuralSubstrate
from ccn_mecad.routing.router import DynamicNeuralRouter, RoutingOutput


CLOUD_NAMES = ("linguistic", "conceptual", "planning", "memory")


@dataclass
class CCNOutput:
    logits: torch.Tensor
    final_state: torch.Tensor
    routing: RoutingOutput
    active_clouds: tuple[str, ...]
    hidden_states: torch.Tensor | None = None


class CCNMECAD(nn.Module):
    """Small sequence classifier for validating the M1 architecture.

    Routing is performed per token position using the current recurrent state.
    Only tokens assigned to a cloud are dispatched to that cloud. The model
    currently performs sequence classification; autoregressive language
    generation is deliberately deferred to a later milestone.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config

        if cfg.num_clouds != len(CLOUD_NAMES):
            raise ValueError(
                f"M1 currently defines exactly {len(CLOUD_NAMES)} clouds; "
                f"received num_clouds={cfg.num_clouds}"
            )

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.shared_substrate = SharedNeuralSubstrate(
            cfg.d_model, cfg.cloud_hidden_dim, cfg.dropout
        )
        self.context_state = ContextStateNetwork(cfg.d_model, cfg.context_state_dim)
        self.router = DynamicNeuralRouter(
            d_model=cfg.d_model,
            state_dim=cfg.context_state_dim,
            num_clouds=cfg.num_clouds,
            active_clouds=cfg.active_clouds,
            temperature=cfg.router_temperature,
        )
        self.clouds = build_clouds(
            d_model=cfg.d_model,
            state_dim=cfg.context_state_dim,
            hidden_dim=cfg.cloud_hidden_dim,
            memory_slots=cfg.memory_slots,
        )
        self.integration_norm = nn.LayerNorm(cfg.d_model)
        self.integration = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.summary = nn.Linear(cfg.d_model + cfg.context_state_dim, cfg.d_model)
        self.classifier = nn.Linear(cfg.d_model, cfg.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        return_hidden_states: bool = False,
    ) -> CCNOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, time]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must contain integer token IDs")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")

        embedded = self.token_embedding(input_ids.long())
        shared = self.shared_substrate(embedded)
        state_sequence, final_state = self.context_state(shared, initial_state)

        routing = self.router(shared, state_sequence)
        batch_size, time_steps, d_model = shared.shape
        flat_shared = shared.reshape(-1, d_model)
        flat_states = state_sequence.reshape(-1, self.config.context_state_dim)
        flat_indices = routing.indices.reshape(-1, self.config.active_clouds)
        flat_weights = routing.weights.reshape(-1, self.config.active_clouds)

        # The shared substrate is computed once. Each specialized cloud receives
        # only the token rows selected for it, which makes the conditional
        # execution path explicit and avoids evaluating every cloud for every token.
        mixed = torch.zeros_like(flat_shared)
        active_indices: list[int] = []

        for cloud_index, cloud in enumerate(self.clouds):
            selected = (flat_indices == cloud_index)
            token_positions = selected.any(dim=-1).nonzero(as_tuple=False).flatten()
            if token_positions.numel() == 0:
                continue

            selected_weights = (
                flat_weights.index_select(0, token_positions)
                * selected.index_select(0, token_positions).to(flat_weights.dtype)
            ).sum(dim=-1)

            cloud_input = flat_shared.index_select(0, token_positions)
            cloud_state = flat_states.index_select(0, token_positions)
            cloud_output = cloud(cloud_input, cloud_state)
            weighted_output = cloud_output * selected_weights.unsqueeze(-1)
            mixed = mixed.index_add(0, token_positions, weighted_output)
            active_indices.append(cloud_index)

        mixed = mixed.reshape(batch_size, time_steps, d_model)
        integrated = self.integration_norm(shared + self.integration(mixed))
        summary = torch.cat((integrated[:, -1, :], final_state), dim=-1)
        logits = self.classifier(torch.tanh(self.summary(summary)))

        active_names = tuple(CLOUD_NAMES[index] for index in active_indices)
        return CCNOutput(
            logits=logits,
            final_state=final_state,
            routing=routing,
            active_clouds=active_names,
            hidden_states=integrated if return_hidden_states else None,
        )

    def parameter_count(self) -> int:
        """Count unique trainable parameters."""
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def active_parameter_count(self, active_clouds: tuple[str, ...]) -> int:
        """Estimate parameters used in this pass, excluding inactive cloud weights.

        This is a parameter-participation count, not a measurement of resident VRAM.
        """
        inactive = set(CLOUD_NAMES).difference(active_clouds)
        inactive_count = 0
        for name, cloud in zip(CLOUD_NAMES, self.clouds):
            if name in inactive:
                inactive_count += sum(p.numel() for p in cloud.parameters() if p.requires_grad)
        return self.parameter_count() - inactive_count

    @staticmethod
    def classification_loss(
        output: CCNOutput,
        targets: torch.Tensor,
        load_balance_weight: float = 0.01,
    ) -> torch.Tensor:
        task_loss = F.cross_entropy(output.logits, targets)
        return task_loss + load_balance_weight * output.routing.load_balance_loss
