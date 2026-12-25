import pytest
import torch

from ccn_mecad.baselines import (
    DenseAllCloudsBaseline,
    DenseSequenceBaseline,
    IndependentCloudBaseline,
)
from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD


def tiny_config(**overrides):
    values = dict(
        vocab_size=32,
        d_model=24,
        context_state_dim=20,
        cloud_hidden_dim=48,
        num_clouds=4,
        active_clouds=2,
        num_classes=2,
        memory_slots=6,
        dropout=0.0,
        router_state_dim=12,
    )
    values.update(overrides)
    return ModelConfig(**values)


@pytest.mark.parametrize("strategy", ["top_k", "expert_choice"])
def test_all_architectures_produce_compatible_logits(strategy):
    config = tiny_config(router_strategy=strategy)
    tokens = torch.randint(0, config.vocab_size, (4, 26))
    models = (
        DenseSequenceBaseline(config),
        DenseAllCloudsBaseline(config),
        IndependentCloudBaseline(config),
        CCNMECAD(config),
    )
    for model in models:
        output = model(tokens)
        assert output.logits.shape == (4, 2)
        assert torch.isfinite(output.logits).all()


@pytest.mark.parametrize("strategy", ["top_k", "expert_choice"])
def test_dense_all_clouds_is_parameter_matched_to_sparse_ccn(strategy):
    config = tiny_config(router_strategy=strategy)
    dense = DenseAllCloudsBaseline(config)
    sparse = CCNMECAD(config)
    assert sum(p.numel() for p in dense.parameters()) == sum(
        p.numel() for p in sparse.parameters()
    )


@pytest.mark.parametrize("strategy", ["top_k", "expert_choice"])
def test_dense_and_sparse_paths_preserve_same_function(strategy):
    config = tiny_config(router_strategy=strategy)
    torch.manual_seed(17)
    sparse = CCNMECAD(config).eval()
    torch.manual_seed(17)
    dense = DenseAllCloudsBaseline(config).eval()
    tokens = torch.randint(0, config.vocab_size, (3, 26))
    sparse_output = sparse(tokens)
    dense_output = dense(tokens)
    assert torch.equal(
        sparse_output.routing.assignment_mask,
        dense_output.routing.assignment_mask,
    )
    assert torch.allclose(
        sparse_output.routing.assignment_weights,
        dense_output.routing.assignment_weights,
    )
    assert torch.allclose(
        sparse_output.logits, dense_output.logits, atol=2e-5, rtol=2e-5
    )


def test_dense_all_clouds_executes_every_cloud_and_backpropagates():
    model = DenseAllCloudsBaseline(tiny_config())
    tokens = torch.randint(0, 32, (4, 26))
    labels = torch.randint(0, 2, (4,))
    output = model(tokens)
    loss = model.classification_loss(output, labels, 0.01)
    loss.backward()
    assert len(output.active_clouds) == 4
    assert all(parameter.grad is not None for cloud in model.clouds for parameter in cloud.parameters())
    assert model.router.network[-1].weight.grad is not None
    assert model.adaptive_memory.key.weight.grad is not None


def test_independent_cloud_baseline_backpropagates():
    model = IndependentCloudBaseline(tiny_config())
    tokens = torch.randint(0, 32, (4, 26))
    labels = torch.randint(0, 2, (4,))
    output = model(tokens)
    loss = model.classification_loss(output, labels)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.router.network[-1].weight.grad is not None
    assert any(parameter.grad is not None for cloud in model.clouds for parameter in cloud.parameters())
