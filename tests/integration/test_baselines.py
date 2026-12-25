import torch

from ccn_mecad.baselines import DenseSequenceBaseline, IndependentCloudBaseline
from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD


def test_all_three_architectures_produce_compatible_logits():
    config = ModelConfig(
        vocab_size=16,
        d_model=24,
        context_state_dim=20,
        cloud_hidden_dim=48,
        num_clouds=4,
        active_clouds=2,
        num_classes=2,
        memory_slots=6,
        dropout=0.0,
    )
    tokens = torch.randint(0, config.vocab_size, (4, 12))
    models = (
        DenseSequenceBaseline(config),
        IndependentCloudBaseline(config),
        CCNMECAD(config),
    )

    for model in models:
        output = model(tokens)
        assert output.logits.shape == (4, 2)
        assert torch.isfinite(output.logits).all()


def test_independent_cloud_baseline_backpropagates():
    config = ModelConfig(
        vocab_size=16,
        d_model=24,
        context_state_dim=20,
        cloud_hidden_dim=48,
        num_clouds=4,
        active_clouds=2,
        num_classes=2,
        memory_slots=6,
        dropout=0.0,
    )
    model = IndependentCloudBaseline(config)
    tokens = torch.randint(0, config.vocab_size, (4, 12))
    labels = torch.randint(0, 2, (4,))
    output = model(tokens)
    loss = model.classification_loss(output, labels)
    loss.backward()

    assert torch.isfinite(loss)
    assert model.router.network[-1].weight.grad is not None
    assert any(parameter.grad is not None for cloud in model.clouds for parameter in cloud.parameters())
