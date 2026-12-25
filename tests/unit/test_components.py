import pytest
import torch

from ccn_mecad.cognition.context_state import ContextStateNetwork
from ccn_mecad.config import ModelConfig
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
    first, state = network(torch.randn(2, 3, 8))
    second, next_state = network(torch.randn(2, 4, 8), initial_state=state)

    assert first.shape == (2, 3, 6)
    assert second.shape == (2, 4, 6)
    assert not torch.allclose(state, next_state)


def test_router_selects_top_k_for_every_token():
    router = DynamicNeuralRouter(16, 12, num_clouds=4, active_clouds=2)
    result = router(torch.randn(2, 7, 16), torch.randn(2, 7, 12))

    assert result.indices.shape == (2, 7, 2)
    assert result.weights.shape == (2, 7, 2)
    assert torch.allclose(result.weights.sum(dim=-1), torch.ones(2, 7), atol=1e-6)
    assert result.load.shape == (4,)
    assert torch.isfinite(result.load_balance_loss)


def test_model_config_rejects_invalid_routing():
    with pytest.raises(ValueError):
        ModelConfig(num_clouds=2, active_clouds=3)
