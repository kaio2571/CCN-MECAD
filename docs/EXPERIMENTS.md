# Experiment Protocol

## Rules
- Run smoke tests before long training.
- Use fixed seeds and save exact configs.
- Keep train, validation, and test partitions separate.
- Report negative results.
- Match parameter and compute budgets where possible.
- Measure end-to-end latency; sparsity does not imply speed.
- Verify the actual device path; do not compare GPU results against silent CPU fallback.
- Treat routing mutual information as descriptive, not proof of expertise.
- Use interventions and held-out task compositions to test functional specialization.

## Experiment matrix

| ID | Variant | CSN context | Recurrent router | Strategy | Adaptive memory |
|---|---|---|---|---|---|
| E00 | Dense baseline | Optional | No | Dense | No |
| E01 | Independent clouds | Yes | Yes | Top-K / Expert Choice | Yes |
| E02 | Full CCN-MECAD | Yes | Yes | Top-K | Yes |
| E03 | Full CCN-MECAD | Yes | Yes | Expert Choice | Yes |
| E04 | Router-context ablation | No router context | Yes | Top-K | Yes |
| E05 | No adaptive memory | Yes | Yes | Top-K | No |
| E06 | Static latent memory | Yes | Yes | Top-K | Static only |
| E07 | Dense all-clouds control | Yes | Yes | Same assignments | Yes |

## Synthetic benchmark
Generate examples with task IDs, observations, relevant and distractor features, targets, and optional delayed information. Use overlapping primitives across tasks to test reuse. Reserve unseen task combinations for compositional generalization.

The existing two-stage benchmark has explicit task markers. Run marker-blind and counterfactual controls before using marker-position routing metrics as evidence of learned task specialization.

## Required metrics
- Task accuracy/loss by task and across held-out compositions.
- Routing scores, assignment counts, assignment coverage, entropy, load and mutual information.
- Total, unique, and active parameter counts.
- Measured latency (median and p95), throughput and tokens/sec where applicable.
- Peak CPU RAM and GPU VRAM.
- Training time and updates.
- Gradient norms for shared and cloud-specific parameters.
- Memory surprise, retrieval relevance and memory-write statistics.
- Energy only when telemetry is calibrated and reproducible.

## Acceptance gates

**Gate A — Correctness:** deterministic forward pass; gradients and tensor shapes valid; shared parameters registered once; dense/sparse equivalence for each strategy; CPU smoke training works.

**Gate B — Specialization:** at least two clouds show different routing preferences on controlled tasks; no cloud is permanently unused; interventions show a measurable cloud contribution; comparisons against fixed and independent controls are reported.

**Gate C — Context benefit:** state-conditioned routing or recurrent state improves a pre-registered context-switch or delayed-recall metric over ablation.

**Gate D — Memory benefit:** adaptive memory improves delayed retrieval against static-slot and no-memory controls without unacceptable latency or instability.

**Gate E — Efficiency:** wall-clock or energy improvement demonstrated at stated quality tolerance, including router, memory, integration, and transfer overhead.

A gate is not passed without command, environment, logs, configuration and result artifact.
