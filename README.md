# CCN-MECAD
### Contextual Cloud Neural Network — Modular Adaptive Cognition Engine

**Status:** M2 mechanisms integrated; automated validation pending  
**Version:** 0.2.0  
**License:** GPL-3.0-or-later

CCN-MECAD is an experimental neural architecture investigating **context-dependent computation through specialized, partially shared neural modules**. It maintains a recurrent contextual state, a recurrent routing state, a shared neural substrate, sparse functional clouds, and a bounded adaptive associative memory.

The project draws inspiration from functional specialization, integration, recurrent dynamics, and adaptive connectivity studied in biological and machine-learning systems. It does **not** claim to reproduce the human brain or to possess emotion, consciousness, or subjective experience.

> **Research principle:** specialize where useful, share where possible, activate what the current context requires, and measure the real computational cost.

## Implemented M2 components

- **Shared Neural Substrate:** one shared representation transformation, computed once.
- **Context State Network:** GRUCell state updated left-to-right, with explicit chunk carry.
- **Recurrent Dynamic Neural Router:** recurrent routing state connects routing decisions across token positions.
- **Top-K routing:** fixed number of selected clouds per token.
- **Expert Choice routing:** each cloud selects a capacity-limited bucket of tokens; tokens may receive zero or multiple clouds.
- **Router regularization:** load-balancing auxiliary loss and router z-loss.
- **Four functional clouds:** linguistic, conceptual, planning, and memory.
- **Surprise-gated associative memory:** bounded online key/value memory that can be carried across chunks.
- **Adaptive MemoryCloud:** combines learned latent slots with online memory reads.
- **Dense control:** computes all clouds but uses the exact same assignment mask and weights as the sparse path.
- **Independent-cloud ablation:** removes the shared substrate.
- **Routing analysis:** reports actual assignments, coverage, load, entropy, and task/primary-cloud dependence.
- **Tests and CI:** shape, gradient, chunk carry, memory carry, assignment capacity, and dense/sparse equivalence.

The recurrent router is inspired by Layerwise Recurrent Router (RMoE), but operates across sequence positions rather than Transformer layers. The associative memory is inspired by Titans, but is not a reproduction of its test-time gradient-trained memory. Expert Choice implements capacity-limited cloud-selected token buckets.

The current model remains a sequence-classification research prototype, **not** a conversational language model. Persistent episodic/semantic stores, natural-language tokenization, autoregressive generation, hardware-specific kernels, and structural plasticity remain future milestones.

## Quick start

Python 3.10+ is required.

```bash
git clone https://github.com/kaio2571/CCN-MECAD.git
cd CCN-MECAD
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python scripts/run_smoke_test.py
pytest -q
```

Train with recurrent Top-K routing:

```bash
python scripts/train_synthetic.py --device cpu --steps 300
```

Train with Expert Choice:

```bash
python scripts/train_synthetic.py --device cpu --router-strategy expert_choice --steps 300
```

Compare Top-K and Expert Choice with the same seeds and budgets:

```bash
python scripts/compare_baselines.py \
  --device cpu --router-strategy top_k \
  --steps 300 --samples 4096 --batch-size 32 \
  --seeds 42,43,44,45,46 \
  --output results/m2_topk.json

python scripts/compare_baselines.py \
  --device cpu --router-strategy expert_choice \
  --steps 300 --samples 4096 --batch-size 32 \
  --seeds 42,43,44,45,46 \
  --output results/m2_expert_choice.json
```

Router-context ablation:

```bash
python scripts/compare_baselines.py --device cpu --disable-router-context \
  --steps 300 --samples 4096 --batch-size 32 \
  --seeds 42,43,44,45,46 \
  --output results/m2_no_context_router.json
```

## Routing and memory state

`CCNOutput` returns:
- `final_state`: CSN contextual state.
- `routing.final_state`: recurrent DNR state.
- `final_memory_state`: associative memory key/value bank.
- `memory_surprise`: per-token memory discrepancy signal.

To continue a sequence in chunks:

```python
first = model(first_chunk)
second = model(
    second_chunk,
    initial_state=first.final_state,
    initial_router_state=first.routing.final_state,
    initial_memory_state=first.final_memory_state.detach(),
)
```

The caller controls state lifetime. New forward calls without initial states begin with empty context/router/memory states.

## Experimental task

Each example consists of two episodes. Each episode contains eight payload bits, four distractor tokens, and a task instruction marker. The second instruction differs from the first and arrives after the second payload and distractors. The label applies the second instruction to the second payload.

The benchmark tests context switching and delayed instructions, not natural-language understanding. Because task markers explicitly encode task identity, future specialization tests must include marker-blind controls and interventions before claiming useful expertise.

## Baseline design

| Baseline | Purpose | Parameter matching |
|---|---|---|
| DenseAllClouds | Evaluate every cloud, then apply the exact same assignment weights | **Exact match** |
| CCN-MECAD | Execute only clouds selected by the active router strategy | Reference |
| IndependentClouds | Remove the shared substrate | Not parameter matched |

Dense/sparse equivalence is tested for both Top-K and Expert Choice. IndependentClouds isolates the shared-substrate question and is not a parameter-matched control.

## Scientific discipline

Every performance claim requires matched controls, reproducible seeds, configuration, software/hardware details, and recorded results. Report null results. Do not infer speed from sparsity or specialization from mutual information alone.

CPU is the correctness reference. GPU execution depends on the installed PyTorch backend. Sparse routing and adaptive memory may add dispatch/loop overhead, so end-to-end measurement is mandatory. The RX 5700 XT acceleration path remains unvalidated.

See:
- [Architecture](docs/ARCHITECTURE.md)
- [Research plan and literature](docs/RESEARCH_PLAN.md)
- [M1 implementation](docs/M1_IMPLEMENTATION.md)
- [M2 implementation](docs/M2_IMPLEMENTATION.md)
- [M1 experiment protocol](docs/EXPERIMENT_PROTOCOL_M1.md)
- [Experiment protocol](docs/EXPERIMENTS.md)
- [Architecture decisions](docs/DECISIONS.md)

## Research references

- [Layerwise Recurrent Router for Mixture-of-Experts — ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/250a6c6a7a7216f5dec1364e9a93abf4-Abstract-Conference.html)
- [Switch Transformers — JMLR 2022](https://jmlr.org/papers/v23/21-0998.html)
- [Expert Choice Routing — NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/2f00ecd787b432c1d36f3de9800728eb-Abstract-Conference.html)
- [Soft MoE — ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/79fea214543ba263952ac3f4e5452b14-Abstract-Conference.html)
- [DeepSeekMoE — ACL 2024](https://aclanthology.org/2024.acl-long.70/)
- [Titans — NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html)

![CCN-MECAD CI](https://github.com/kaio2571/CCN-MECAD/actions/workflows/ci.yml/badge.svg?branch=main)

**Repository:** https://github.com/kaio2571/CCN-MECAD
