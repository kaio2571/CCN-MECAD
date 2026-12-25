"""Routing diagnostics, including specialization by task context."""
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
    """Summarize cloud selection where the delayed task instruction is revealed."""
    indices = routing.indices.detach().cpu()
    probabilities = routing.probabilities.detach().cpu()
    tasks = task_ids.detach().long().cpu()

    if indices.ndim != 3 or probabilities.ndim != 3:
        raise ValueError("routing indices/probabilities must be [batch, time, clouds]")
    if indices.shape[0] != tasks.shape[0]:
        raise ValueError("task_ids batch dimension must match routing output")
    if not 0 <= marker_position < indices.shape[1]:
        raise ValueError("marker_position is outside the routing sequence")

    num_clouds = probabilities.shape[-1]
    if torch.any((tasks < 0) | (tasks > 3)):
        raise ValueError("task_ids must be in the range [0, 3]")

    marker_indices = indices[:, marker_position, :]
    marker_probabilities = probabilities[:, marker_position, :]
    primary = marker_indices[:, 0]
    joint = torch.zeros(4, num_clouds, dtype=torch.float64)
    task_report: dict[str, Any] = {}

    for task_id in range(4):
        mask = tasks == task_id
        count = int(mask.sum().item())
        if count == 0:
            continue
        primary_counts = torch.bincount(primary[mask], minlength=num_clouds).to(torch.float64)
        selection_counts = torch.bincount(
            marker_indices[mask].reshape(-1), minlength=num_clouds
        ).to(torch.float64)
        mean_probabilities = marker_probabilities[mask].mean(dim=0)
        entropy = -(
            mean_probabilities * mean_probabilities.clamp_min(1e-12).log()
        ).sum()
        normalized_entropy = (
            float(entropy.item() / math.log(num_clouds)) if num_clouds > 1 else 0.0
        )
        joint[task_id] = primary_counts
        task_report[str(task_id)] = {
            "samples": count,
            "primary_cloud_counts": primary_counts.to(torch.int64).tolist(),
            "primary_cloud_fraction": (primary_counts / count).tolist(),
            "top_k_selection_counts": selection_counts.to(torch.int64).tolist(),
            "top_k_selection_fraction": (
                selection_counts / (count * marker_indices.shape[-1])
            ).tolist(),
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

    overall_counts = torch.bincount(indices.reshape(-1), minlength=num_clouds)
    return {
        "marker_position": marker_position,
        "primary_cloud_task_mutual_information_normalized": normalized_mutual_information,
        "overall_top_k_token_assignments": overall_counts.tolist(),
        "per_task": task_report,
        "interpretation": (
            "Higher task-cloud mutual information indicates more task-dependent primary "
            "routing; it does not by itself prove useful specialization."
        ),
    }
