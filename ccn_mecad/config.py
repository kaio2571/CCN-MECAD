"""Validated configuration for the CCN-MECAD research prototype."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 256
    context_state_dim: int = 256
    cloud_hidden_dim: int = 512
    num_clouds: int = 4
    active_clouds: int = 2
    num_classes: int = 2
    memory_slots: int = 16
    dropout: float = 0.1
    router_temperature: float = 1.0
    router_state_dim: int = 64
    router_strategy: str = "top_k"
    router_use_context: bool = True
    expert_choice_capacity_factor: float = 1.25
    adaptive_memory_enabled: bool = True

    def __post_init__(self) -> None:
        positive = {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "context_state_dim": self.context_state_dim,
            "cloud_hidden_dim": self.cloud_hidden_dim,
            "num_clouds": self.num_clouds,
            "active_clouds": self.active_clouds,
            "num_classes": self.num_classes,
            "memory_slots": self.memory_slots,
            "router_state_dim": self.router_state_dim,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"Configuration values must be positive: {', '.join(invalid)}")
        if self.active_clouds > self.num_clouds:
            raise ValueError("active_clouds cannot exceed num_clouds")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1)")
        if self.router_temperature <= 0.0:
            raise ValueError("router_temperature must be greater than zero")
        if self.router_strategy not in {"top_k", "expert_choice"}:
            raise ValueError("router_strategy must be 'top_k' or 'expert_choice'")
        if self.expert_choice_capacity_factor <= 0.0:
            raise ValueError("expert_choice_capacity_factor must be greater than zero")

    @classmethod
    def from_mappings(
        cls,
        model_values: Mapping[str, Any],
        router_values: Mapping[str, Any] | None = None,
    ) -> "ModelConfig":
        """Build config while keeping router settings in the YAML router section."""
        values = dict(model_values)
        router = dict(router_values or {})
        if "strategy" in router:
            values["router_strategy"] = router["strategy"]
        if "capacity_factor" in router:
            values["expert_choice_capacity_factor"] = router["capacity_factor"]
        if "use_context" in router:
            values["router_use_context"] = router["use_context"]
        return cls(**values)
