# CCN-MECAD
### Contextual Cloud Neural Network — Modular Adaptive Cognition Engine

**Status:** M1 code implemented; 16 CPU tests and smoke benchmarks passing; scientific evaluation pending  
**Version:** 0.1.0  
**License:** GPL-3.0-or-later

CCN-MECAD is an experimental neural architecture investigating **context-dependent computation through specialized, partially shared neural modules**. The model maintains a recurrent contextual state, routes tokens to a sparse subset of functional clouds, reuses a shared neural substrate, and integrates selected outputs.

The project draws inspiration from functional specialization, integration, recurrent dynamics, and adaptive connectivity studied in biological neural systems. It does **not** claim to reproduce the human brain or to possess emotion, consciousness, or subjective experience.

> **Research principle:** specialize where useful, share where possible, activate what the current context requires, and measure the real computational cost.

## Implemented M1 components

- **Shared Neural Substrate:** one shared representation transformation, computed once.
- **Context State Network:** GRUCell updated from left to right, with state carry across chunks.
- **Four clouds:** linguistic, conceptual, planning, and memory.
- **Dynamic Neural Router:** state-conditioned Top-K selection per token.
- **Sparse dispatch:** each cloud receives only the token rows routed to it.
- **Integration/readout:** weighted cloud fusion and sequence classification.
- **Synthetic task:** two episodes, explicit context switch, delayed task instructions, and distractors.
- **Baselines:** parameter-identical dense-all-clouds control and independent-cloud ablation.
- **Routing analysis:** cloud preference grouped by task at the second task marker.
- **Tests and CI:** shape, gradients, routing, context-switch data, and baseline checks.

The memory cloud currently reads a small trainable latent slot bank. It is **not** persistent episodic or semantic memory. The current model is a sequence-classification research prototype, **not** a conversational language model. Natural-language tokenization, autoregressive generation, external memory, structural plasticity, and optimized hardware kernels remain future milestones.

## Architecture

\`\`\`text
Input token IDs
      |
      v
Token Embeddings
      |
      v
Shared Neural Substrate
      |
      +-----------------------------+
      |                             |
      v                             v
Context State Network          Dynamic Router
      |                        (features + state)
      v                             |
Per-token recurrent state           v
                              Top-K selection
                                    |
             +----------------------+------------------+
             |                      |                  |
             v                      v                  v
        Linguistic              Conceptual          Planning / Memory
          Cloud                   Cloud                 Clouds
             |                      |                  |
             +----------------------+------------------+
                                    |
                                    v
                            Weighted integration
                                    |
                                    v
                             Sequence classifier
\`\`\`

Batch-wide \`active_clouds\` indicates whether a cloud received at least one token in the batch. It is **not** evidence of specialization. Use the task-conditioned routing report to study cloud preferences at the second task marker.

## Quick start

Python 3.10+ is required.

\`\`\`bash
git clone https://github.com/kaio2571/CCN-MECAD.git
cd CCN-MECAD
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python scripts/run_smoke_test.py
pytest -q
\`\`\`

Train the small synthetic prototype:

\`\`\`bash
python scripts/train_synthetic.py --device auto --steps 300
\`\`\`

Run the controlled baseline experiment:

\`\`\`bash
python scripts/compare_baselines.py \\
  --device cpu \\
  --steps 300 \\
  --samples 4096 \\
  --batch-size 32 \\
  --seeds 42,43,44,45,46
\`\`\`

The comparison script writes a JSON report under \`results/\`, which is ignored by Git. Use shorter runs for smoke tests; use multiple seeds and longer runs for scientific interpretation.

## Experimental task

Each example consists of two episodes. Each episode contains eight payload bits, four distractor tokens, and a task instruction marker. The second instruction is guaranteed to differ from the first and arrives after the second payload and distractors. The label applies the second instruction to the second payload.

Task instructions represent parity, first-bit recall, delayed XOR, or majority. The task is a controlled test of recurrent context and delayed instruction use, not natural-language understanding.

## Baseline design

| Baseline | Purpose | Parameter matching |
|---|---|---|
| DenseAllClouds | Evaluate every cloud for every token but retain only the same Top-K outputs | **Exact match** with CCN-MECAD |
| CCN-MECAD | Evaluate only Top-K selected clouds per token | Reference |
| IndependentClouds | Remove the shared substrate | Architectural ablation; count is reported, not assumed equal |

The primary comparison is DenseAllClouds versus CCN-MECAD. They use the same model modules, Top-K indices, selected weights, and trainable parameter count. The dense control computes unselected cloud outputs and discards them, isolating execution cost. IndependentClouds isolates the shared-substrate question and is not a parameter-matched control.

## Routing diagnostics

The comparison report includes:
- Primary cloud assignments at the second task marker, grouped by current task.
- Top-K selection fractions and mean router probabilities per task.
- Normalized router entropy.
- Normalized mutual information between task ID and primary cloud selection.
- Overall assignment counts and validation accuracy by task.

Mutual information indicates task-dependent routing, not useful expertise by itself. It must be interpreted alongside task performance, repeated seeds, and ablations.

## Hardware

Initial target: AMD Radeon RX 5700 XT (8 GB VRAM), 15 GB system RAM, Intel i5-12400F. CPU is the correctness reference. GPU execution depends on the installed PyTorch build. Standard PyTorch does not provide a general Vulkan training backend; support for the exact AMD GPU/software stack must be validated independently.

Sparse routing does not automatically reduce latency or VRAM. Inactive parameters may remain resident, and dispatch overhead can outweigh saved arithmetic. Only end-to-end measurements can establish efficiency.

## Milestones

| Milestone | Scope | Status |
|---|---|---|
| M0 | Research plan and architecture specification | Published |
| M1 | Neural core, four clouds, recurrent state, router, classifier, tests | Implemented; CPU CI passed |
| M1-SCI | Parameter-matched baselines, context-switch task, routing analysis, repeated-seed evaluation | Implemented; full experiment pending |
| M2 | More demanding context tasks, ablations, specialization analysis | In progress |
| M3 | Persistent episodic/semantic memory | Planned |
| M4 | Adaptive routing and measured resource efficiency | Planned |
| M5 | Tokenizer, language modeling, autoregressive generation | Planned |
| M6 | Controlled structural plasticity | Research |

## Scientific discipline

Every performance claim requires matched controls, reproducible seeds, configuration, software/hardware details, and recorded results. Report null results. Do not infer speed from Top-K sparsity or specialization from batch-wide cloud activity.

See:
- [Architecture](docs/ARCHITECTURE.md)
- [Research plan](docs/RESEARCH_PLAN.md)
- [M1 implementation notes](docs/M1_IMPLEMENTATION.md)
- [M1 experiment protocol](docs/EXPERIMENT_PROTOCOL_M1.md)
- [Experiment protocol](docs/EXPERIMENTS.md)
- [Architecture decisions](docs/DECISIONS.md)

## References

These works motivate components; they do not prove that the combined architecture is novel or effective.

- [Mamba-2: Transformers are SSMs](https://arxiv.org/abs/2405.21060)
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
- [Sparsely-Gated Mixture-of-Experts](https://arxiv.org/abs/1701.06538)
- [Modular Networks: Learning to Decompose Neural Computation](https://arxiv.org/abs/1806.04365)
- [Pathways: Asynchronous Distributed Dataflow for ML](https://arxiv.org/abs/2203.12533)
- [Switch Transformers](https://arxiv.org/abs/2101.03961)

![CCN-MECAD CI](https://github.com/kaio2571/CCN-MECAD/actions/workflows/ci.yml/badge.svg?branch=main)

**Repository:** https://github.com/kaio2571/CCN-MECAD
