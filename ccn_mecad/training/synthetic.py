"""Synthetic two-stage context-switching and delayed-recall task."""
from __future__ import annotations

import torch

TASK_TOKEN_OFFSET = 10
PAYLOAD_TOKEN_OFFSET = 4
FIRST_TASK_MARKER_POSITION = 12
SECOND_TASK_MARKER_POSITION = 25
MIN_SEQUENCE_LENGTH = 26


def task_targets(bits: torch.Tensor, task_ids: torch.Tensor) -> torch.Tensor:
    """Apply one of four binary functions to an eight-bit payload."""
    if bits.ndim != 2 or bits.shape[1] != 8:
        raise ValueError("bits must have shape [samples, 8]")
    if task_ids.ndim != 1 or task_ids.shape[0] != bits.shape[0]:
        raise ValueError("task_ids must have shape [samples]")
    if torch.any((task_ids < 0) | (task_ids > 3)):
        raise ValueError("task_ids must be in the range [0, 3]")

    parity = bits.sum(dim=1).remainder(2)
    direct = bits[:, 0]
    delayed_xor = torch.bitwise_xor(bits[:, 0], bits[:, 7])
    majority = (bits.sum(dim=1) >= 4).long()
    values = torch.stack((parity, direct, delayed_xor, majority), dim=1)
    return values.gather(1, task_ids.long().unsqueeze(1)).squeeze(1).long()


def make_context_switching_data(
    samples: int,
    sequence_length: int = MIN_SEQUENCE_LENGTH,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build two episodes with a context switch and delayed task instruction.

    Each episode contains eight payload bits, four distractors, then a task
    marker. The second task differs from the first. The label uses the second
    episode's payload and task marker, requiring retention through distractors
    and use of the latest context. This is an architecture probe, not an NLP task.

    Tokens 4-5 encode payload bits, 6-9 are distractors, and 10-13 are task
    markers for parity, direct bit, delayed XOR, and majority respectively.
    """
    if samples <= 0:
        raise ValueError("samples must be positive")
    if sequence_length < MIN_SEQUENCE_LENGTH:
        raise ValueError(f"sequence_length must be at least {MIN_SEQUENCE_LENGTH}")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    first_task = torch.randint(0, 4, (samples,), generator=generator)
    task_shift = torch.randint(1, 4, (samples,), generator=generator)
    second_task = (first_task + task_shift).remainder(4)
    payloads = torch.randint(0, 2, (samples, 2, 8), generator=generator)
    distractors = torch.randint(6, 10, (samples, 2, 4), generator=generator)
    input_ids = torch.empty(samples, sequence_length, dtype=torch.long)

    input_ids[:, 0:8] = payloads[:, 0, :] + PAYLOAD_TOKEN_OFFSET
    input_ids[:, 8:12] = distractors[:, 0, :]
    input_ids[:, FIRST_TASK_MARKER_POSITION] = first_task + TASK_TOKEN_OFFSET

    input_ids[:, 13:21] = payloads[:, 1, :] + PAYLOAD_TOKEN_OFFSET
    input_ids[:, 21:25] = distractors[:, 1, :]
    input_ids[:, SECOND_TASK_MARKER_POSITION] = second_task + TASK_TOKEN_OFFSET

    if sequence_length > MIN_SEQUENCE_LENGTH:
        trailing = torch.randint(
            6, 10, (samples, sequence_length - MIN_SEQUENCE_LENGTH), generator=generator
        )
        input_ids[:, MIN_SEQUENCE_LENGTH:] = trailing

    labels = task_targets(payloads[:, 1, :], second_task)
    return input_ids, labels
