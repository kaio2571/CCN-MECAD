"""Deterministic synthetic context-switching task for architecture validation."""
from __future__ import annotations

import torch


def make_context_switching_data(
    samples: int,
    sequence_length: int = 12,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a four-task binary classification dataset.

    Token 0-3 identifies the task, token 4/5 encodes payload bits, and tokens
    6-9 are distractors. Tasks require parity, direct recall, delayed XOR, or
    majority detection. This is a controlled routing/state test, not a language
    understanding benchmark.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    if sequence_length < 12:
        raise ValueError("sequence_length must be at least 12")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    task_ids = torch.randint(0, 4, (samples,), generator=generator)
    bits = torch.randint(0, 2, (samples, 8), generator=generator)
    distractors = torch.randint(6, 10, (samples, sequence_length - 9), generator=generator)

    input_ids = torch.zeros(samples, sequence_length, dtype=torch.long)
    input_ids[:, 0] = task_ids
    input_ids[:, 1:9] = bits + 4
    input_ids[:, 9:] = distractors

    labels = torch.zeros(samples, dtype=torch.long)
    parity = bits.sum(dim=1).remainder(2)
    direct = bits[:, 0]
    delayed_xor = torch.bitwise_xor(bits[:, 0], bits[:, 7])
    majority = (bits.sum(dim=1) >= 4).long()

    for task_id, values in enumerate((parity, direct, delayed_xor, majority)):
        mask = task_ids == task_id
        labels[mask] = values[mask]

    return input_ids, labels
