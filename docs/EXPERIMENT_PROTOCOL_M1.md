# M1 Scientific Experiment Protocol

## Purpose

Determine whether context-conditioned sparse cloud execution produces useful specialization and computational advantages. This is a measurement protocol, not a claim that the hypothesis is true.

## Task

Each sequence contains two episodes:
- 8 payload bits (token IDs 4-5),
- 4 distractors (token IDs 6-9),
- a task instruction marker (token IDs 10-13).

The second instruction is guaranteed to differ from the first and arrives only after the second payload and distractors. The target is computed by applying the second instruction to the second payload. The model must retain information through distractors and use the latest context.

Task functions:
- 0: parity of eight bits.
- 1: first bit.
- 2: XOR of first and last bit.
- 3: majority of eight bits.

This task does not establish language understanding or human-like cognition.

## Model comparisons

### Primary parameter-matched comparison

DenseAllCloudsBaseline and CCN-MECAD share the same modules and have exactly the same trainable parameter count. They differ in execution policy:
- Dense control evaluates all four clouds for every token and weights all outputs with full router probabilities.
- CCN-MECAD uses Top-K sparse dispatch.

This isolates dispatch sparsity while preserving the same selected function, architecture, weights, and parameter count.

### Architectural ablation

IndependentCloudBaseline removes the shared substrate. Its parameter count is not assumed to match; it must be reported. It tests the shared-operator hypothesis, not sparse-routing speed.

## Routing diagnostics

Report:
- Primary cloud assignment at the second task marker, grouped by task ID.
- Top-K selection fraction per task.
- Mean full router probabilities per task.
- Normalized router entropy.
- Normalized mutual information between task ID and primary cloud assignment.
- Overall assignment counts.

Batch-wide active_clouds only indicates whether a cloud received any token in the batch. It is not a specialization metric.

Task-cloud mutual information indicates task-dependent routing, not useful specialization by itself. Interpret it together with validation accuracy, ablations, and held-out seeds.

## Reproducibility

Exploratory multi-seed command:

\`\`\`bash
python scripts/compare_baselines.py \\
  --device cpu \\
  --steps 300 \\
  --samples 4096 \\
  --batch-size 32 \\
  --seeds 42,43,44,45,46
\`\`\`

For target GPU runs, record driver, PyTorch version, backend, and device. Keep seeds, sample counts, optimizer steps, and batch sizes identical across models.

DenseAllCloudsBaseline and CCN-MECAD are exactly parameter matched. IndependentCloudBaseline is an architectural ablation and is not.

## Interpretation

- **Evidence of specialization:** stable task-dependent routing preferences across seeds, accompanied by non-degraded task performance and no dead/collapsed clouds.
- **Evidence of context use:** better performance on delayed second instructions than a no-state or shuffled-context ablation.
- **Evidence of compute benefit:** lower measured end-to-end latency, memory traffic, or energy at stated quality tolerance. Top-K selection alone is not evidence.
- **Null result:** no stable task-dependent routing, no state benefit, or higher latency/energy after routing overhead. Record it without tuning against the test set.

## Required metadata

Commit SHA, host CPU/GPU, RAM/VRAM, OS, Python/PyTorch version, backend, device, seeds, configuration, sample count, optimizer, updates, total/active parameters, routing distributions, per-task metrics, latency median/p95, peak memory, and calibrated energy where available.
