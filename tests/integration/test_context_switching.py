import torch

from ccn_mecad.routing.analysis import summarize_routing_by_task
from ccn_mecad.routing.router import DynamicNeuralRouter
from ccn_mecad.training.synthetic import (
    FIRST_TASK_MARKER_POSITION,
    SECOND_TASK_MARKER_POSITION,
    make_context_switching_data,
    task_targets,
)


def test_sequence_contains_context_switch_and_delayed_instructions():
    tokens, labels = make_context_switching_data(128, seed=23)
    first_task = tokens[:, FIRST_TASK_MARKER_POSITION] - 10
    second_task = tokens[:, SECOND_TASK_MARKER_POSITION] - 10

    assert tokens.shape == (128, 26)
    assert torch.all(first_task != second_task)
    assert torch.all((first_task >= 0) & (first_task < 4))
    assert torch.all((second_task >= 0) & (second_task < 4))
    second_payload = tokens[:, 13:21] - 4
    assert torch.equal(labels, task_targets(second_payload, second_task))


def test_context_switch_data_is_reproducible_and_supports_trailing_distractors():
    first_x, first_y = make_context_switching_data(32, sequence_length=30, seed=123)
    second_x, second_y = make_context_switching_data(32, sequence_length=30, seed=123)
    assert torch.equal(first_x, second_x)
    assert torch.equal(first_y, second_y)
    assert first_x.shape == (32, 30)
    assert torch.all((first_x[:, 26:] >= 6) & (first_x[:, 26:] <= 9))


def test_routing_analysis_reports_task_conditioned_preferences():
    router = DynamicNeuralRouter(8, 8, num_clouds=4, active_clouds=2)
    routing = router(torch.randn(16, 26, 8), torch.randn(16, 26, 8))
    task_ids = torch.arange(16).remainder(4)
    report = summarize_routing_by_task(routing, task_ids, marker_position=25)

    assert set(report["per_task"]) == {"0", "1", "2", "3"}
    assert 0.0 <= report["primary_cloud_task_mutual_information_normalized"] <= 1.0
    for values in report["per_task"].values():
        assert sum(values["primary_cloud_counts"]) == values["samples"]
        assert abs(sum(values["top_k_selection_fraction"]) - 1.0) < 1e-5
