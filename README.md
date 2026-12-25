# CCN-MECAD
### Contextual Cloud Neural Network — Modular Adaptive Cognition Engine

**Status:** M1 core and baseline runner implemented; CPU tests passing; benchmark validation pending  
**Version:** 0.1.0  
**License:** GPL-3.0-or-later

CCN-MECAD is an experimental neural architecture investigating **context-dependent computation through specialized, partially shared neural modules**. The model maintains a recurrent contextual state, routes tokens to a sparse subset of functional clouds, reuses a shared neural substrate, and integrates selected outputs.

The project draws inspiration from principles studied in biological neural systems—functional specialization, integration, recurrence, and adaptive connectivity. It does **not** claim to reproduce the human brain or to possess emotion, consciousness, or subjective experience.

> **Research principle:** specialize where useful, share where possible, activate what the current context requires, and measure the real computational cost.

## What is implemented

The M1 prototype now contains:

- **Shared Neural Substrate:** one shared representation transformation computed once and consumed by all selected clouds.
- **Context State Network:** a GRUCell updated from left to right, with state carry between chunks.
- **Four functional clouds:** linguistic, conceptual, planning, and memory transformations.
- **Dynamic Neural Router:** state-conditioned Top-K selection for every token position.
- **Sparse dispatch:** each cloud is called only for token positions routed to it.
- **Integration and classifier:** selected cloud outputs are weighted and fused with the shared representation.
- **Synthetic context-switching task:** deterministic data for initial end-to-end training.
- **Unit and integration tests:** tensor shapes, routing, recurrent state, gradients, and parameter uniqueness.

The memory cloud currently reads a small trainable latent slot bank. It is **not** yet a persistent episodic or semantic memory system.

The current model is a sequence-classification research prototype, **not a conversational language model**. Tokenization for natural language, autoregressive generation, external memory, structural plasticity, and optimized hardware kernels are later milestones.

## Architecture

\`\`\`text
Input token IDs
      |
      v
Token Embeddings
      |
      v
Shared Neural Substrate  <--- computed once
      |
      +----------------------------+
      |                            |
      v                            v
Context State Network        Router(features, state)
      |                            |
      v                            v
Per-token recurrent state    Top-K cloud selection
                                   |
                 +-----------------+------------------+
                 |                 |                  |
                 v                 v                  v
            Linguistic         Conceptual         Planning / Memory
              Cloud              Cloud                 Clouds
                 |                 |                  |
                 +-----------------+------------------+
                                   |
                                   v
                        Weighted integration
                                   |
                                   v
                         Sequence classifier
                                   |
                                   v
                         Final recurrent state
\`\`\`

Routing is performed per token position, not once for the entire sequence. The router conditions on both the shared representation and the recurrent state at that position. Only selected token rows are dispatched to a cloud.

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

Run a short synthetic training experiment:

\`\`\`bash
python scripts/train_synthetic.py --device auto --steps 300
\`\`\`

Options:

- \`--device auto\`: use CUDA/ROCm if the installed PyTorch build reports it, otherwise CPU.
- \`--device cpu\`: force CPU reference execution.
- \`--device cuda\`: require a CUDA-compatible PyTorch runtime.
- \`--config configs/prototype.yaml\`: choose model/training configuration.
- \`--steps 300\`: number of optimizer updates.

The training script saves a checkpoint under \`results/\`, which is ignored by Git.

## Initial configuration

The default prototype uses four clouds, Top-2 routing, a 256-dimensional representation, a 256-dimensional recurrent state, and a small learned memory-slot bank. The actual parameter count is printed by the smoke test; do not infer compute savings from the Top-K value alone.

The initial hardware target is the AMD Radeon RX 5700 XT (8 GB VRAM), 15 GB system RAM, and Intel i5-12400F. CPU is the correctness baseline. GPU execution depends on the installed PyTorch build. Standard PyTorch does not provide a general Vulkan training backend; ROCm availability for this exact GPU and software stack must be validated independently.

## Research goals

The project investigates whether an integrated architecture combining:

1. Shared neural operations.
2. Recurrent contextual state.
3. Specialized functional clouds.
4. State-conditioned sparse routing.
5. Adaptive memory.

can improve capability per parameter or per unit of measured compute over matched dense and modular baselines.

## Experimental milestones

| Milestone | Scope | Status |
|---|---|---|
| M0 | Research plan, architecture specification, project scaffold | Published |
| M1 | Shared substrate, four clouds, recurrent state, router, classifier, tests | Implemented; validation pending |
| M2 | Dense and independent-cloud baseline runner; quantitative comparisons | Runner implemented; results pending |
| M3 | Episodic/semantic memory and delayed recall | Planned |
| M4 | Adaptive routing and measured resource efficiency | Planned |
| M5 | Tokenizer, language modeling, autoregressive generation | Planned |
| M6 | Controlled structural plasticity and module reorganization | Research |

## Required baselines

Every performance claim must be compared against:

- **Dense baseline:** a conventional network with a similar parameter budget.
- **Independent clouds:** specialized modules without shared operators.
- **Shared clouds with fixed routing:** shared substrate without learned routing.
- **Full CCN-MECAD:** shared substrate, recurrent state, Top-K routing, and working state.

Match training data, update count, optimizer, parameter budget, and compute budget where possible. Record mismatches explicitly.

## Evaluation metrics

- Task accuracy/loss and held-out compositional generalization.
- Routing counts, entropy, and load balance.
- Total, unique, and active parameter counts.
- End-to-end latency (median and p95) and throughput.
- Peak CPU RAM and GPU VRAM.
- Training time, optimizer updates, and gradient norms.
- Energy only when telemetry is calibrated and reproducible.

**Important:** sparse routing does not automatically reduce wall-clock time or VRAM. Inactive parameters may remain resident, and dispatch overhead can outweigh saved arithmetic. Only end-to-end measurements can establish efficiency.

## Repository layout

\`\`\`text
CCN-MECAD/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── configs/
├── docs/
├── ccn_mecad/
│   ├── core/
│   ├── cognition/
│   ├── clouds/
│   ├── routing/
│   ├── memory/
│   ├── integration/
│   ├── training/
│   └── evaluation/
├── scripts/
├── tests/
│   ├── unit/
│   └── integration/
├── datasets/
├── benchmarks/
├── experiments/
└── results/
\`\`\`

## Research references

The following works motivate parts of the design; they do not prove that the combined architecture is novel or effective.

- [Mamba-2: Transformers are SSMs](https://arxiv.org/abs/2405.21060)
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)
- [Sparsely-Gated Mixture-of-Experts](https://arxiv.org/abs/1701.06538)
- [Modular Networks: Learning to Decompose Neural Computation](https://arxiv.org/abs/1806.04365)
- [Pathways: Asynchronous Distributed Dataflow for ML](https://arxiv.org/abs/2203.12533)
- [Switch Transformers](https://arxiv.org/abs/2101.03961)

See [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md) for the current hypothesis and experimental plan.

## License and contribution discipline

The implementation is licensed under **GNU GPL-3.0-or-later**. Third-party research papers and code retain their own licenses and must be attributed individually.

No capability or efficiency claim is considered validated without reproducible experiments, baseline comparisons, configuration, environment details, and recorded results.

**Repository:** https://github.com/kaio2571/CCN-MECAD
