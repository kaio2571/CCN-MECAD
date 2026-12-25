# Experiment Protocol

## Rules
- Run smoke tests before long training.
- Use fixed seeds and save exact configs.
- Keep train, validation, and test partitions separate.
- Report negative results.
- Match parameter and compute budgets where possible.
- Measure end-to-end latency; sparsity does not imply speed.
- Verify the actual device path; do not compare GPU results against silent CPU fallback.

## Experiment matrix

| ID | Variant | State | Shared ops | Learned routing | Memory |
|---|---|---|---|---|---|
| E00 | Dense baseline | Optional | N/A | No | No |
| E01 | Independent clouds | Yes | No | Yes | No |
| E02 | Shared clouds, fixed routing | Yes | Yes | No | No |
| E03 | Full CCN-MECAD | Yes | Yes | Yes | Working |
| E04 | No-state ablation | No | Yes | Yes | Working |
| E05 | No-sharing ablation | Yes | No | Yes | Working |
| E06 | Adaptive K | Yes | Yes | Yes | Working |

## Synthetic benchmark
Generate examples with task IDs, observations, relevant and distractor features, targets, and optional delayed information. Use overlapping primitives across tasks to test reuse. Reserve unseen task combinations for compositional generalization.

## Required metrics
- Task accuracy/loss.
- Routing counts, entropy, load balance.
- Total, unique, and active parameter counts.
- Measured latency (median and p95), throughput.
- Peak CPU RAM and GPU VRAM.
- Training time and updates.
- Gradient norms for shared and cloud-specific parameters.
- Energy only when telemetry is calibrated and reproducible.

## Acceptance gates

**Gate A — Correctness:** deterministic forward pass; gradients and tensor shapes valid; router indices valid; shared parameters registered once; CPU smoke training works.

**Gate B — Specialization:** at least two clouds show different routing preferences on controlled tasks; no cloud is permanently unused; comparisons against fixed and independent controls are reported.

**Gate C — Context benefit:** state-conditioned routing or recurrent state improves a pre-registered context-switch or delayed-recall metric over ablation.

**Gate D — Efficiency:** wall-clock or energy improvement demonstrated at stated quality tolerance, including router, integration, and transfer overhead.

A gate is not passed without command, environment, logs, and result artifact.
