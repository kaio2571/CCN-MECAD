import pytest
import torch

from ccn_mecad.cognition.context_state import ContextStateNetwork
from ccn_mecad.config import ModelConfig
from ccn_mecad.memory.associative import SurpriseGatedAssociativeMemory
from ccn_mecad.routing.router import DynamicNeuralRouter


def test_context_state_is_recurrent_and_returns_every_step():
    network = ContextStateNetwork(input_dim=12, state_dim=10)
    sequence = torch.randn(3, 5, 12)
    states, final_state = network(sequence)
    assert states.shape == (3, 5, 10)
    assert final_state.shape == (3, 10)
    assert torch.allclose(states[:, -1], final_state)


def test_context_state_accepts_prior_chunk_state():
    network = ContextStateNetwork(input_dim=8, state_dim=6)
    _, state = network(torch.randn(2, 3, 8))
    second, next_state = network(torch.randn(2, 4, 8), initial_state=state)
    assert second.shape == (2, 4, 6)
    assert not torch.allclose(state, next_state)


def test_router_selects_top_k_for_every_token_and_carries_recurrence():
    router = DynamicNeuralRouter(16, 12, num_clouds=4, active_clouds=2)
    features, states = torch.randn(2, 7, 16), torch.randn(2, 7, 12)
    result = router(features, states)
    next_result = router(features[:, :2], states[:, :2], result.final_state)
    assert result.indices.shape == (2, 7, 2)
    assert result.weights.shape == (2, 7, 2)
    assert result.assignment_mask.shape == (2, 7, 4)
    assert result.assignment_weights.shape == (2, 7, 4)
    assert torch.allclose(result.weights.sum(dim=-1), torch.ones(2, 7), atol=1e-6)
    assert result.load.shape == (4,)
    assert torch.isfinite(result.load_balance_loss)
    assert torch.isfinite(result.z_loss)
    assert next_result.final_state.shape == result.final_state.shape


def test_expert_choice_has_fixed_capacity_per_cloud_and_variable_token_assignments():
    router = DynamicNeuralRouter(
        16, 12, num_clouds=4, active_clouds=2, strategy="expert_choice",
        capacity_factor=1.0,
    )
    result = router(torch.randn(2, 8, 16), torch.randn(2, 8, 12))
    expected_capacity = 8
    assert torch.equal(
        result.assignment_mask.sum(dim=(0, 1)),
        torch.full((4,), expected_capacity),
    )
    assignments_per_token = result.assignment_mask.sum(dim=-1)
    assert torch.all(assignments_per_token <= 4)
    assert torch.isfinite(result.assignment_weights).all()
    assert torch.allclose(
        result.assignment_weights.sum(dim=-1)[assignments_per_token > 0],
        torch.ones_like(assignments_per_token[assignments_per_token > 0], dtype=torch.float32),
        atol=1e-6,
    )


def test_adaptive_memory_reads_history_and_carries_state_between_chunks():
    memory = SurpriseGatedAssociativeMemory(d_model=8, state_dim=6, slots=4)
    features = torch.randn(2, 3, 8)
    states = torch.randn(2, 3, 6)
    first = memory(features[:, :2], states[:, :2])
    second = memory(
        features[:, 2:], states[:, 2:], initial_state=first.final_state
    )
    assert first.reads.shape == (2, 2, 8)
    assert first.surprise.shape == (2, 2)
    assert torch.allclose(first.reads[:, 0], torch.zeros_like(first.reads[:, 0]))
    assert torch.equal(first.final_state.valid.sum(dim=-1), torch.full((2,), 2))
    assert torch.equal(second.final_state.valid.sum(dim=-1), torch.full((2,), 3))
    assert second.final_state.write_position == 3
    assert torch.isfinite(second.reads).all()


def test_model_config_rejects_invalid_routing():
    with pytest.raises(ValueError):
        ModelConfig(num_clouds=2, active_clouds=3)
    with pytest.raises(ValueError):
        ModelConfig(router_strategy="soft_moe")
