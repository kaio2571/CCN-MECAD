import torch

from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD
from ccn_mecad.training.synthetic import make_context_switching_data


def tiny_config(**overrides):
    values = dict(
        vocab_size=16,
        d_model=32,
        context_state_dim=24,
        cloud_hidden_dim=64,
        num_clouds=4,
        active_clouds=2,
        num_classes=2,
        memory_slots=8,
        dropout=0.0,
        router_state_dim=12,
    )
    values.update(overrides)
    return ModelConfig(**values)


def test_model_forward_and_backward():
    model = CCNMECAD(tiny_config())
    input_ids = torch.randint(0, 16, (6, 12))
    targets = torch.randint(0, 2, (6,))
    output = model(input_ids, return_hidden_states=True)
    loss = model.classification_loss(output, targets)
    loss.backward()

    assert output.logits.shape == (6, 2)
    assert output.hidden_states.shape == (6, 12, 32)
    assert output.final_state.shape == (6, 24)
    assert output.routing.indices.shape == (6, 12, 2)
    assert output.routing.assignment_mask.shape == (6, 12, 4)
    assert output.routing.final_state.shape == (6, 12)
    assert output.final_memory_state.keys.shape == (6, 8, 32)
    assert output.memory_surprise.shape == (6, 12)
    assert torch.isfinite(loss)
    assert model.shared_substrate.up.weight.grad is not None
    assert model.context_state.cell.weight_ih.grad is not None
    assert model.router.network[-1].weight.grad is not None
    assert model.adaptive_memory.key.weight.grad is not None
    assert any(parameter.grad is not None for cloud in model.clouds for parameter in cloud.parameters())


def test_model_carries_context_router_and_memory_between_chunks():
    model = CCNMECAD(tiny_config())
    first = model(torch.randint(0, 16, (2, 5)))
    second = model(
        torch.randint(0, 16, (2, 5)),
        initial_state=first.final_state,
        initial_router_state=first.routing.final_state,
        initial_memory_state=first.final_memory_state.detach(),
    )
    assert second.final_state.shape == first.final_state.shape
    assert second.routing.final_state.shape == first.routing.final_state.shape
    assert second.final_memory_state.write_position == 2
    assert not torch.allclose(first.final_state, second.final_state)


def test_expert_choice_model_backpropagates():
    model = CCNMECAD(tiny_config(router_strategy="expert_choice"))
    tokens = torch.randint(0, 16, (4, 10))
    targets = torch.randint(0, 2, (4,))
    output = model(tokens)
    loss = model.classification_loss(output, targets)
    loss.backward()
    assert torch.isfinite(loss)
    assert output.routing.assignment_mask.shape == (4, 10, 4)
    assert all(name in output.active_clouds for name in ("linguistic", "conceptual", "planning", "memory"))


def test_synthetic_context_data_is_reproducible():
    first_x, first_y = make_context_switching_data(32, seed=123)
    second_x, second_y = make_context_switching_data(32, seed=123)
    assert torch.equal(first_x, second_x)
    assert torch.equal(first_y, second_y)
    assert set(first_y.tolist()).issubset({0, 1})
