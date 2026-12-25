"""Routing diagnostics based on actual token-to-cloud assignments."""
from __future__ import annotations

import math
from typing import Any

import torch

from ccn_mecad.routing.router import RoutingOutput


def summarize_routing_by_task(
    routing: RoutingOutput,
    task_ids: torch.Tensor,
    marker_position: int = 25,
) -> dict[str, Any]:
    """Report assignment coverage, cloud loads and task/primary-cloud dependence."""
    assignments = routing.assignment_mask.detach().cpu().to(torch.bool)
    assignment_weights = routing.assignment_weights.detach().cpu()
    probabilities = routing.probabilities.detach().cpu()
    tasks = task_ids.detach().long().cpu()

    if assignments.ndim != 3 or probabilities.ndim != 3:
        raise ValueError("routing assignments/probabilities must be [batch, time, clouds]")
    if assignments.shape[:2] != probabilities.shape[:2]:
        raise ValueError("routing assignment and probability shapes must match")
    if assignments.shape[0] != tasks.shape[0]:
        raise ValueError("task_ids batch dimension must match routing output")
    if not 0 <= marker_position < assignments.shape[1]:
        raise ValueError("marker_position is outside the routing sequence")

    num_clouds = probabilities.shape[-1]
    if torch.any((tasks < 0) | (tasks > 3)):
        raise ValueError("task_ids must be in the range [0, 3]")

    marker_assignments = assignments[:, marker_position, :]
    marker_weights = assignment_weights[:, marker_position, :]
    marker_probabilities = probabilities[:, marker_position, :]
    coverage = marker_assignments.any(dim=-1)
    primary = marker_weights.argmax(dim=-1)
    joint = torch.zeros(4, num_clouds, dtype=torch.float64)
    task_report: dict[str, Any] = {}

    for task_id in range(4):
        task_mask = tasks == task_id
        assigned_mask = task_mask & coverage
        sample_count = int(task_mask.sum().item())
        assigned_count = int(assigned_mask.sum().item())
        selection_counts = marker_assignments[task_mask].sum(dim=0).to(torch.float64)
        mean_probabilities = marker_probabilities[task_mask].mean(dim=0)
        entropy = -(
            mean_probabilities * mean_probabilities.clamp_min(1e-12).log()
        ).sum()
        normalized_entropy = (
            float(entropy.item() / math.log(num_clouds)) if num_clouds > 1 else 0.0
        )
        if assigned_count:
            primary_counts = torch.bincount(
                primary[assigned_mask], minlength=num_clouds
            ).to(torch.float64)
            joint[task_id] = primary_counts
        else:
            primary_counts = torch.zeros(num_clouds, dtype=torch.float64)
        task_report[str(task_id)] = {
            "samples": sample_count,
            "assigned_samples": assigned_count,
            "assignment_coverage": assigned_count / max(1, sample_count),
            "primary_cloud_counts": primary_counts.to(torch.int64).tolist(),
            "primary_cloud_fraction": (
                (primary_counts / assigned_count).tolist()
                if assigned_count else [0.0] * num_clouds
            ),
            "cloud_assignment_counts": selection_counts.to(torch.int64).tolist(),
            "cloud_assignment_fraction_per_sample": (
                selection_counts / max(1, sample_count)
            ).tolist(),
            "mean_assignments_per_sample": float(
                marker_assignments[task_mask].sum(dim=-1).float().mean().item()
            ),
            "mean_router_probability": mean_probabilities.tolist(),
            "normalized_router_entropy": normalized_entropy,
        }

    total = joint.sum()
    if total.item() == 0:
        normalized_mutual_information = 0.0
    else:
        joint_probability = joint / total
        task_marginal = joint_probability.sum(dim=1, keepdim=True)
        cloud_marginal = joint_probability.sum(dim=0, keepdim=True)
        expected = task_marginal @ cloud_marginal
        nonzero = joint_probability > 0
        mutual_information = (
            joint_probability[nonzero]
            * (joint_probability[nonzero] / expected[nonzero]).log()
        ).sum()
        positive_tasks = task_marginal[task_marginal > 0]
        positive_clouds = cloud_marginal[cloud_marginal > 0]
        task_entropy = -(positive_tasks * positive_tasks.log()).sum()
        cloud_entropy = -(positive_clouds * positive_clouds.log()).sum()
        normalizer = torch.sqrt(task_entropy * cloud_entropy)
        normalized_mutual_information = (
            float((mutual_information / normalizer).item())
            if normalizer.item() > 0 else 0.0
        )

    return {
        "marker_position": marker_position,
        "primary_cloud_task_mutual_information_normalized": normalized_mutual_information,
        "assignment_coverage": float(coverage.float().mean().item()),
        "cloud_assignment_counts": marker_assignments.sum(dim=0).tolist(),
        "mean_assignments_per_token": float(
            marker_assignments.sum(dim=-1).float().mean().item()
        ),
        "per_task": task_report,
        "interpretation": (
            "Task-cloud mutual information measures task-dependent primary routing only "
            "among assigned samples; it does not prove useful specialization. "
            "Assignment coverage and cloud interventions must also be evaluated."
        ),
    }
