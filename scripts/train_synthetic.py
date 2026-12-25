"""Train the CCN-MECAD M2 prototype on the synthetic context-switching task."""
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
    parser.add_argument("--router-strategy", choices=("top_k", "expert_choice"))
    parser.add_argument("--disable-router-context", action="store_true")
    parser.add_argument("--output", default="results/ccn_mecad_m2.pt")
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
    router_config = dict(raw_config.get("router", {}))
    if args.router_strategy:
        router_config["strategy"] = args.router_strategy
    if args.disable_router_context:
        router_config["use_context"] = False
    config = ModelConfig.from_mappings(raw_config["model"], router_config)

    device = resolve_device(args.device)
    model = CCNMECAD(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=float(raw_config.get("training", {}).get("weight_decay", 0.01)),
    )

    train_x, train_y = make_context_switching_data(args.samples, seed=args.seed)
    model.train()
    load_balance_weight = float(router_config.get("load_balance_weight", 0.01))
    router_z_loss_weight = float(router_config.get("z_loss_weight", 0.001))
    for step in range(1, args.steps + 1):
        indices = torch.randint(0, args.samples, (args.batch_size,))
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
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=float(raw_config.get("training", {}).get("gradient_clip_norm", 1.0)),
        )
        optimizer.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            accuracy = (output.logits.argmax(dim=-1) == batch_y).float().mean().item()
            mean_surprise = (
                output.memory_surprise.mean().item()
                if output.memory_surprise is not None else 0.0
            )
            print(
                f"step={step:04d}/{args.steps} loss={loss.item():.4f} "
                f"accuracy={accuracy:.3f} "
                f"router={config.router_strategy} "
                f"active={','.join(output.active_clouds)} "
                f"memory_surprise={mean_surprise:.3f}"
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
            "router_strategy": config.router_strategy,
            "memory_enabled": config.adaptive_memory_enabled,
        },
        output_path,
    )
    print(f"validation_accuracy={valid_accuracy:.4f}")
    print(f"checkpoint={output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
