"""Train the M1 model on the deterministic synthetic context-switching task."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from ccn_mecad.config import ModelConfig
from ccn_mecad.model import CCNMECAD
from ccn_mecad.training.synthetic import make_context_switching_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/ccn_mecad_m1.pt")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested, but torch.cuda.is_available() is false")
    return torch.device(name)


def main() -> int:
    args = parse_args()
    if args.steps <= 0 or args.samples <= 0 or args.batch_size <= 0:
        raise ValueError("steps, samples, and batch-size must be positive")

    torch.manual_seed(args.seed)
    with Path(args.config).open("r", encoding="utf-8") as stream:
        raw_config = yaml.safe_load(stream)
    config = ModelConfig(**raw_config["model"])

    device = resolve_device(args.device)
    model = CCNMECAD(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=float(raw_config.get("training", {}).get("weight_decay", 0.01)),
    )

    train_x, train_y = make_context_switching_data(args.samples, seed=args.seed)
    model.train()
    for step in range(1, args.steps + 1):
        indices = torch.randint(0, args.samples, (args.batch_size,))
        batch_x = train_x[indices].to(device)
        batch_y = train_y[indices].to(device)

        optimizer.zero_grad(set_to_none=True)
        output = model(batch_x)
        loss = model.classification_loss(
            output,
            batch_y,
            load_balance_weight=float(raw_config.get("router", {}).get("load_balance_weight", 0.01)),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            accuracy = (output.logits.argmax(dim=-1) == batch_y).float().mean().item()
            print(
                f"step={step:04d}/{args.steps} "
                f"loss={loss.item():.4f} accuracy={accuracy:.3f} "
                f"active={','.join(output.active_clouds)}"
            )

    model.eval()
    valid_x, valid_y = make_context_switching_data(
        max(256, args.batch_size * 4), seed=args.seed + 1
    )
    with torch.no_grad():
        valid_output = model(valid_x.to(device))
        valid_accuracy = (
            valid_output.logits.argmax(dim=-1).cpu() == valid_y
        ).float().mean().item()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": config.__dict__,
            "seed": args.seed,
            "validation_accuracy": valid_accuracy,
        },
        output_path,
    )
    print(f"validation_accuracy={valid_accuracy:.4f}")
    print(f"checkpoint={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
