# CCN-MECAD
### Contextual Cloud Neural Network — Modular Adaptive Cognition Engine

**Status:** Research prototype / architecture specification  
**Version:** 0.1.0 (initial scaffold)  
**License:** GPL-3.0-or-later (see [LICENSE](LICENSE))

CCN-MECAD is an experimental neural architecture project investigating **context-dependent computation through specialized, partially shared neural modules**. Its central hypothesis is that a model can maintain an internal contextual state, route computation to a small subset of functional modules, reuse shared operations across modules, and retrieve memory according to the current task.

This project is inspired by principles studied in biological neural systems—functional specialization, integration, recurrent state, plasticity, and adaptive resource allocation. It does **not** claim to reproduce the human brain, explain subjective experience, or create feelings or consciousness.

> **Research principle:** specialize where useful, share where possible, activate what the current context requires, and measure the real computational cost.

---

## 1. Research goals

The project investigates whether an integrated architecture combining the following mechanisms can improve capability per parameter and per unit of compute:

1. **Shared Neural Substrate (SNS):** reusable neural operators and shared representations used by multiple functional clouds.
2. **Context State Network (CSN):** recurrent state summarizing task-relevant context, objectives, uncertainty, novelty, and memory demand.
3. **Contextual Cloud Network (CCN):** specialized neural modules with local parameters and state, connected through explicit interfaces.
4. **Dynamic Neural Router (DNR):** input- and state-conditioned selection of modules and communication paths.
5. **Adaptive Memory System (AMS):** working, episodic, and semantic memory with controlled retrieval and consolidation.
6. **Integration and Generation:** combines selected module outputs into a shared representation and, in later stages, produces language or task outputs.

These are research components, not claims that every capability is already implemented.

## 2. Architecture overview

```text
Inputs: tokens / observations / objectives / feedback
                         |
                         v
             Shared Neural Substrate
             (shared representations/operators)
                         |
                         v
              Context State Network
             (recurrent state z_t)
                         |
                         v
              Dynamic Neural Router
                (conditional routing)
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
     Linguistic       Conceptual      Planning       Memory
       Cloud            Cloud          Cloud         Cloud
          |              |              |              |
          +--------------+--------------+--------------+
                         |
               Shared operators / adapters
                         |
                         v
             Integration and readout
                         |
                 Output / prediction
                         |
                         v
             State update and learning
```

The diagram is conceptual. The first implementation will use a small, fixed set of clouds. Dynamic creation, merging, pruning, and rewiring of modules are future research topics and will not be assumed to work without experiments.

## 3. Core mathematical formulation

Let:

- (x_t) be the current input representation;
- (z_t) be the recurrent contextual state;
- (g_t) be the active objective or task representation;
- (M_t) be memory retrieved for the current step;
- (A_t) be the selected set of modules.

A first state update can be written as:

[
z_t = F_\theta(z_{t-1}, x_t, g_t, M_t)
]

The router computes module scores:

[
s_t = R_\phi(x_t, z_t, g_t, M_t)
]

and selects a sparse set:

[
A_t = \operatorname{TopK}(s_t, k)
]

The selected modules process the representation:

[
h_t = \operatorname{Integrate}
\left(
\{C_i(x_t,z_t;\theta_i): i\in A_t\},
S(x_t;\theta_s)
\right)
]

where (S) denotes shared operations and (C_i) a specialized cloud.

A task-dependent training objective may combine:

[
\mathcal{L} =
\mathcal{L}_{task}
+ \lambda_r\mathcal{L}_{routing}
+ \lambda_c\mathcal{L}_{compute}
+ \lambda_m\mathcal{L}_{memory}
+ \lambda_s\mathcal{L}_{sharing}
]

The terms and coefficients must be defined for each experiment. Routing regularization must avoid both **collapse** (one cloud handles everything) and forced uniform usage (all clouds are used even when unnecessary). Compute loss must be measured against actual execution cost, not merely the number of selected modules.

## 4. Initial experimental scope

The first milestone is **not** a competitive chat model. It is a controlled proof of architecture.

| Item | Initial target |
|---|---|
| Framework | Python + PyTorch |
| Prototype scale | Approximately 20–30M parameters (budget, not yet measured) |
| Clouds | 4 initial functional clouds |
| Routing | Top-2 as a baseline; compare other policies |
| Context window | 128–256 steps/tokens for initial tests |
| Initial precision | FP32 baseline; evaluate lower precision later |
| Primary tasks | Routing, memory retrieval, context switching, multi-step synthetic tasks |
| Hardware target | AMD RX 5700 XT 8 GB, 15 GB RAM, Intel i5-12400F |

Hardware acceleration is a hypothesis to validate. Do not assume PyTorch/Vulkan support, GPU training stability, or that the whole model and optimizer state will fit in VRAM. Run a small backend capability test before committing to full training. CPU fallback must remain available.

## 5. Experimental milestones

### M0 — Research baseline and reproducibility
- Freeze terminology and architecture interfaces.
- Implement dense and independent-module baselines.
- Define deterministic synthetic datasets and metrics.
- Record hardware, software, seeds, and training budgets.

### M1 — Core architecture
- Shared substrate and reusable operators.
- Four cloud modules with a common interface.
- Context state network.
- Dynamic router with inspectable routing decisions.
- Integration/readout layer.

### M2 — Controlled specialization
- Train on tasks with distinct and overlapping skills.
- Measure specialization, routing entropy, load balance, and interference.
- Compare independent parameters with shared operators/adapters.

### M3 — Context and memory
- Working-memory state.
- Episodic retrieval and semantic lookup.
- Context switches, distractors, delayed recall, and multi-step tasks.
- Evaluate retrieval precision/recall and state persistence.

### M4 — Adaptive compute
- Compare dense, Top-1, Top-2, and adaptive routing.
- Measure wall-clock latency, throughput, peak RAM/VRAM, parameter count, activated parameters, and energy where available.
- Include routing overhead and data-transfer costs.

### M5 — Language integration
- Add tokenizer, embeddings, sequence modeling, and autoregressive decoder only after the core architecture passes controlled tests.
- Compare quality at matched parameter and compute budgets.
- Document limitations and failure cases.

### M6 — Plasticity and structural adaptation (long-term research)
- Investigate module growth, pruning, merging, and connection adaptation.
- Protect against catastrophic forgetting and destructive parameter sharing.
- Require checkpointing, rollback, and stability tests.

## 6. Required baselines

Every claimed improvement must be compared against appropriately matched controls:

- **Dense baseline:** conventional network with similar parameter count.
- **Independent clouds:** specialized modules without parameter sharing.
- **Shared clouds:** specialized modules plus shared substrate.
- **Full CCN-MECAD:** shared substrate, recurrent context, dynamic routing, and memory.

Match training data, optimizer, number of updates, parameter budget, and compute budget where possible. Report mismatches explicitly.

## 7. Evaluation metrics

- Task accuracy / loss and generalization to held-out combinations.
- Routing quality, entropy, load balance, and cloud utilization.
- Shared-parameter reuse and gradient interference.
- Total and activated parameters.
- FLOPs or a clearly stated compute proxy.
- End-to-end latency and throughput.
- Peak CPU RAM and GPU VRAM.
- Memory retrieval precision, recall, and latency.
- Catastrophic forgetting after sequential tasks.
- Energy consumption when reliable telemetry is available.

**Important:** sparse routing does not automatically save wall-clock time or VRAM. Small sparse operations can be slower than dense kernels; inactive parameters may still occupy memory. Benchmarks must measure actual execution.

## 8. Repository structure

```text
CCN-MECAD/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── .gitignore
├── .editorconfig
├── configs/
│   ├── prototype.yaml
│   └── experiment.yaml
├── docs/
│   ├── ARCHITECTURE.md
│   ├── RESEARCH_PLAN.md
│   ├── EXPERIMENTS.md
│   ├── DECISIONS.md
│   └── GLOSSARY.md
├── ccn_mecad/
│   ├── __init__.py
│   ├── core/
│   ├── cognition/
│   ├── clouds/
│   ├── memory/
│   ├── routing/
│   ├── integration/
│   ├── training/
│   └── evaluation/
├── datasets/
│   └── README.md
├── scripts/
│   ├── check_environment.py
│   └── run_smoke_test.py
├── tests/
│   ├── unit/
│   └── integration/
├── benchmarks/
│   └── README.md
├── experiments/
│   └── README.md
└── results/
    └── .gitkeep
```

## 9. Development principles

- PyTorch is the initial research implementation; optimize only after profiling.
- Keep model components independently testable and expose stable interfaces.
- Keep shared parameters explicit; avoid accidental copies of shared modules.
- Make routing decisions observable and reproducible.
- Support CPU execution as the reference path.
- No performance claims without measured baselines.
- No claim of biological equivalence, emotion, consciousness, or subjective experience.
- Save experiment configuration, random seed, commit SHA, environment, and metrics with every result.
- Never commit datasets, model checkpoints, secrets, or machine-specific paths.

## 10. License and attribution

The project is licensed under **GNU General Public License v3.0 or later**. See [LICENSE](LICENSE). Research papers and third-party implementations retain their own licenses and must be attributed individually. A bibliography and implementation notes belong in the documentation before code is adapted.

## 11. Current status

This repository is an initial research scaffold. The architecture is specified at a conceptual and mathematical level; the neural modules, training pipeline, GPU backend, and benchmark results remain to be implemented and validated.

The first acceptance target is M1: a runnable small model with four clouds, shared operators, a recurrent contextual state, a trainable router, unit tests, and a baseline comparison.

---

**Project:** CCN-MECAD  
**Repository:** https://github.com/kaio2571/CCN-MECAD
