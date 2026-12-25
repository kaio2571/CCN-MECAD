"""Compare dense, independent-cloud, and full CCN-MECAD models."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from ccn_mecad.baselines import DenseSequenceBaseline, IndependentCloudBaseline
from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD
from ccn_mecad.training.synthetic import make_context_switching_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/baseline_comparison.json")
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
        if isinstance(model, DenseSequenceBaseline):
            loss = model.classification_loss(output, batch_y)
        else:
            loss = model.classification_loss(output, batch_y, load_balance_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    synchronize(device)
    training_seconds = time.perf_counter() - start
    model.eval()

    eval_x = valid_x[: min(128, valid_x.shape[0])].to(device)
    eval_y = valid_y[: eval_x.shape[0]].to(device)
    with torch.no_grad():
        for _ in range(3):
            model(eval_x)
        synchronize(device)
        timings = []
        for _ in range(10):
            tick = time.perf_counter()
            model(eval_x)
            synchronize(device)
            timings.append((time.perf_counter() - tick) * 1000.0)
        prediction = model(eval_x).logits.argmax(dim=-1)
        accuracy = (prediction == eval_y).float().mean().item()

    result: dict[str, Any] = {
        "model": name,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_seconds": round(training_seconds, 4),
        "inference_batch_size": int(eval_x.shape[0]),
        "inference_latency_ms_median": round(float(torch.tensor(timings).median().item()), 4),
        "validation_accuracy": round(accuracy, 6),
        "device": str(device),
    }
    if device.type == "cuda":
        result["peak_device_memory_mb"] = round(
            torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2
        )
    return result


def main() -> int:
    args = parse_args()
    if min(args.steps, args.samples, args.batch_size) <= 0:
        raise ValueError("steps, samples, and batch-size must be positive")

    with Path(args.config).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    config = ModelConfig(**raw["model"])
    device = resolve_device(args.device)
    train_x, train_y = make_context_switching_data(args.samples, seed=args.seed)
    valid_x, valid_y = make_context_switching_data(
        max(256, args.batch_size * 4), seed=args.seed + 1
    )
    load_balance_weight = float(raw.get("router", {}).get("load_balance_weight", 0.01))

    builders = (
        ("dense_recurrent", lambda: DenseSequenceBaseline(config)),
        ("independent_clouds", lambda: IndependentCloudBaseline(config)),
        ("ccn_mecad", lambda: CCNMECAD(config)),
    )
    results = []
    for name, builder in builders:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model = builder()
        result = train_and_evaluate(
            name,
            model,
            train_x,
            train_y,
            valid_x,
            valid_y,
            device,
            args.steps,
            args.batch_size,
            args.seed,
            load_balance_weight,
        )
        results.append(result)
        print(json.dumps(result, sort_keys=True))

    report = {
        "experiment": "synthetic_context_switching",
        "seed": args.seed,
        "steps_per_model": args.steps,
        "training_samples": args.samples,
        "results": results,
        "note": (
            "Exploratory baseline: parameter counts and runtime are reported, "
            "but model sizes are not automatically matched. Do not claim superiority "
            "from this run alone."
        ),
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"comparison_report={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
