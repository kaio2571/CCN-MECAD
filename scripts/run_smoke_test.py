"""Run a quick CPU forward/backward validation of the integrated M2 model."""
from __future__ import annotations

import torch

from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD


def main() -> int:
    torch.manual_seed(42)
    config = ModelConfig(
        vocab_size=64,
        d_model=32,
        context_state_dim=32,
        cloud_hidden_dim=64,
        num_clouds=4,
        active_clouds=2,
        num_classes=2,
        memory_slots=8,
        dropout=0.0,
        router_state_dim=16,
    )
    model = CCNMECAD(config)
    input_ids = torch.randint(0, config.vocab_size, (4, 12))
    targets = torch.randint(0, config.num_classes, (4,))

    output = model(input_ids, return_hidden_states=True)
    loss = model.classification_loss(output, targets)
    loss.backward()

    if not torch.isfinite(loss):
        raise RuntimeError("Smoke test produced a non-finite loss")
    if model.shared_substrate.up.weight.grad is None:
        raise RuntimeError("Shared substrate did not receive gradients")
    if model.router.network[-1].weight.grad is None:
        raise RuntimeError("Router did not receive gradients")
    if model.adaptive_memory is not None and model.adaptive_memory.key.weight.grad is None:
        raise RuntimeError("Adaptive associative memory did not receive gradients")

    print("CCN-MECAD M2 smoke test: PASS")
    print(f"Parameters: {model.parameter_count():,}")
    print(f"Active clouds: {', '.join(output.active_clouds)}")
    print(f"Active-parameter estimate: {model.active_parameter_count(output.active_clouds):,}")
    print(f"Logits shape: {tuple(output.logits.shape)}")
    print(f"Memory surprise: {output.memory_surprise.mean().item():.6f}")
    print(f"Loss: {loss.item():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
