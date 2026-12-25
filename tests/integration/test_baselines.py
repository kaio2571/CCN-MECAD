import torch

from ccn_mecad.baselines import (
    DenseAllCloudsBaseline,
    DenseSequenceBaseline,
    IndependentCloudBaseline,
)
from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD


def tiny_config():
    return ModelConfig(
        vocab_size=32,
        d_model=24,
        context_state_dim=20,
        cloud_hidden_dim=48,
        num_clouds=4,
        active_clouds=2,
        num_classes=2,
        memory_slots=6,
        dropout=0.0,
    )


def test_all_architectures_produce_compatible_logits():
    config = tiny_config()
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


def test_dense_all_clouds_is_parameter_matched_to_sparse_ccn():
    config = tiny_config()
    dense = DenseAllCloudsBaseline(config)
    sparse = CCNMECAD(config)
    dense_count = sum(parameter.numel() for parameter in dense.parameters())
    sparse_count = sum(parameter.numel() for parameter in sparse.parameters())
    assert dense_count == sparse_count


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
