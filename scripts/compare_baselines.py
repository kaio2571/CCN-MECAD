"""Compare M2 dense/sparse cloud execution and routing strategies."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from ccn_mecad.baselines import DenseAllCloudsBaseline, IndependentCloudBaseline
from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD
from ccn_mecad.routing.analysis import summarize_routing_by_task
from ccn_mecad.training.synthetic import make_context_switching_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--router-strategy", choices=("top_k", "expert_choice"))
    parser.add_argument("--disable-router-context", action="store_true")
    parser.add_argument("--output", default="results/m2_comparison.json")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested, but torch.cuda.is_available() is false")
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_and_evaluate(
    name: str,
    model: torch.nn.Module,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    valid_x: torch.Tensor,
    valid_y: torch.Tensor,
    device: torch.device,
    steps: int,
    batch_size: int,
    seed: int,
    load_balance_weight: float,
    router_z_loss_weight: float,
) -> dict[str, Any]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    start = time.perf_counter()

    for _ in range(steps):
        indices = torch.randint(0, train_x.shape[0], (batch_size,), generator=generator)
        batch_x = train_x[indices].to(device)
        batch_y = train_y[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch_x)
        loss = model.classification_loss(
            output,
            batch_y,
            load_balance_weight=load_balance_weight,
            router_z_loss_weight=router_z_loss_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    synchronize(device)
    training_seconds = time.perf_counter() - start
    model.eval()

    eval_count = min(256, valid_x.shape[0])
    eval_x = valid_x[:eval_count].to(device)
    eval_y = valid_y[:eval_count].to(device)
    with torch.no_grad():
        for _ in range(3):
            model(eval_x)
        synchronize(device)
        timings: list[float] = []
        for _ in range(15):
            tick = time.perf_counter()
            model(eval_x)
            synchronize(device)
            timings.append((time.perf_counter() - tick) * 1000.0)
        output = model(eval_x)
        prediction = output.logits.argmax(dim=-1)
        accuracy = (prediction == eval_y).float().mean().item()

    task_ids = (eval_x[:, 25] - 10).detach().cpu()
    per_task_accuracy: dict[str, float] = {}
    for task_id in range(4):
        mask = task_ids.to(device) == task_id
        if mask.any():
            per_task_accuracy[str(task_id)] = (
                (prediction[mask] == eval_y[mask]).float().mean().item()
            )

    result: dict[str, Any] = {
        "model": name,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_seconds": round(training_seconds, 4),
        "inference_batch_size": int(eval_x.shape[0]),
        "inference_latency_ms_median": round(statistics.median(timings), 4),
        "inference_latency_ms_p95": round(
            sorted(timings)[min(len(timings) - 1, int(0.95 * len(timings)))], 4
        ),
        "validation_accuracy": round(accuracy, 6),
        "validation_accuracy_by_task": {
            key: round(value, 6) for key, value in per_task_accuracy.items()
        },
        "device": str(device),
        "routing_analysis": summarize_routing_by_task(
            output.routing, task_ids, marker_position=25
        ),
        "memory_surprise_mean": (
            round(output.memory_surprise.mean().item(), 6)
            if output.memory_surprise is not None else None
        ),
    }
    if device.type == "cuda":
        result["peak_device_memory_mb"] = round(
            torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2
        )
    return result


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for model_name in sorted({run["model"] for run in runs}):
        selected = [run for run in runs if run["model"] == model_name]
        accuracy = [run["validation_accuracy"] for run in selected]
        latency = [run["inference_latency_ms_median"] for run in selected]
        summary[model_name] = {
            "seeds": [run["seed"] for run in selected],
            "parameters": selected[0]["parameters"],
            "validation_accuracy_mean": statistics.mean(accuracy),
            "validation_accuracy_population_std": (
                statistics.pstdev(accuracy) if len(accuracy) > 1 else 0.0
            ),
            "inference_latency_ms_median_mean": statistics.mean(latency),
        }
    return summary


def main() -> int:
    args = parse_args()
    if min(args.steps, args.samples, args.batch_size) <= 0:
        raise ValueError("steps, samples, and batch-size must be positive")
    seeds = [int(part.strip()) for part in args.seeds.split(",") if part.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must contain at least one unique integer")

    with Path(args.config).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    router_config = dict(raw.get("router", {}))
    if args.router_strategy:
        router_config["strategy"] = args.router_strategy
    if args.disable_router_context:
        router_config["use_context"] = False
    config = ModelConfig.from_mappings(raw["model"], router_config)
    device = resolve_device(args.device)
    load_balance_weight = float(router_config.get("load_balance_weight", 0.01))
    router_z_loss_weight = float(router_config.get("z_loss_weight", 0.001))
    builders = (
        ("dense_all_clouds", DenseAllCloudsBaseline),
        ("independent_clouds", IndependentCloudBaseline),
        ("ccn_mecad", CCNMECAD),
    )

    all_runs: list[dict[str, Any]] = []
    parameter_matching: dict[str, Any] = {}
    for seed in seeds:
        train_x, train_y = make_context_switching_data(args.samples, seed=seed)
        valid_x, valid_y = make_context_switching_data(
            max(512, args.batch_size * 8), seed=seed + 10000
        )
        torch.manual_seed(seed)
        dense_model = DenseAllCloudsBaseline(config)
        torch.manual_seed(seed)
        ccn_model = CCNMECAD(config)
        dense_parameters = sum(p.numel() for p in dense_model.parameters())
        ccn_parameters = sum(p.numel() for p in ccn_model.parameters())
        parameter_matching[str(seed)] = {
            "dense_all_clouds": dense_parameters,
            "ccn_mecad": ccn_parameters,
            "exact_match": dense_parameters == ccn_parameters,
        }
        if dense_parameters != ccn_parameters:
            raise RuntimeError("Dense-all-clouds control must match CCN-MECAD parameter count")

        del dense_model, ccn_model
        for name, builder in builders:
            torch.manual_seed(seed)
            model = builder(config)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            result = train_and_evaluate(
                name, model, train_x, train_y, valid_x, valid_y,
                device, args.steps, args.batch_size, seed,
                load_balance_weight, router_z_loss_weight,
            )
            result["seed"] = seed
            result["parameter_matched_to_ccn"] = (
                result["parameters"] == ccn_parameters
            )
            all_runs.append(result)
            print(json.dumps(result, sort_keys=True))

    report = {
        "experiment": "m2_recurrent_router_expert_choice_and_adaptive_memory",
        "router_strategy": config.router_strategy,
        "router_use_context": config.router_use_context,
        "adaptive_memory_enabled": config.adaptive_memory_enabled,
        "expert_choice_capacity_factor": config.expert_choice_capacity_factor,
        "router_z_loss_weight": router_z_loss_weight,
        "seeds": seeds,
        "steps_per_model_per_seed": args.steps,
        "training_samples_per_seed": args.samples,
        "batch_size": args.batch_size,
        "device": str(device),
        "parameter_matching": parameter_matching,
        "aggregate": summarize_runs(all_runs),
        "runs": all_runs,
        "notes": [
            "dense_all_clouds and ccn_mecad use identical modules and assignments; only cloud execution differs",
            "independent_clouds removes the shared substrate and is not parameter matched",
            "router recurrence is across sequence positions, an adaptation inspired by layerwise recurrent routing",
            "expert_choice assigns a capacity-limited token bucket per cloud; tokens may receive zero or multiple clouds",
            "adaptive associative memory is a bounded surprise-gated fast key/value memory, inspired by but not equivalent to Titans",
            "mutual information is a routing diagnostic, not proof of useful specialization",
            "sparse routing is not assumed to be faster; dispatch and memory overhead are included in latency",
        ],
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"comparison_report={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
