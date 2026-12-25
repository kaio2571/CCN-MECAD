"""Validated configuration for the CCN-MECAD prototype."""
from __future__ import annotations

from dataclasses import dataclass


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
