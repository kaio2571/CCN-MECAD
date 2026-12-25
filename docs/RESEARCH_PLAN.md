# Research Plan

## Research question

Can a neural architecture combining recurrent contextual state, specialized clouds, shared neural operators, and learned sparse routing improve capability per parameter or per measured compute over matched dense and modular baselines?

## Hypotheses
- **H1:** state-conditioned routing improves context-switch tasks over input-only routing.
- **H2:** shared operators reduce total parameters versus independent clouds while preserving performance on tasks with overlapping primitives.
- **H3:** cloud-specific paths develop measurable task preferences under multi-task training.
- **H4:** recurrent state improves delayed recall and multi-step performance over a no-state ablation.
- **H5:** conditional execution can reduce measured compute or energy at bounded quality loss. Wall-clock improvement is not assumed.

Each hypothesis must be tested against a null result. Do not change benchmark definitions after observing results without recording the change.

## Literature map

These works motivate components; they do not establish that the complete CCN-MECAD combination is novel or effective.

1. **Mamba-2: Transformers are SSMs** (Dao & Gu, 2024). https://arxiv.org/abs/2405.21060
2. **Titans: Learning to Memorize at Test Time** (Google Research, 2025). https://arxiv.org/abs/2501.00663
3. **Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer** (Shazeer et al., 2017). https://arxiv.org/abs/1701.06538
4. **Modular Networks: Learning to Decompose Neural Computation** (Andreas et al.). https://arxiv.org/abs/1806.04365
5. **Pathways: Asynchronous Distributed Dataflow for ML**. https://arxiv.org/abs/2203.12533
6. **Switch Transformers** (Fedus et al., 2021). https://arxiv.org/abs/2101.03961

For additional papers, record title, authors, venue, year, DOI/URL, and relevance. Verify publication metadata before labeling a paper peer-reviewed.

## Experimental design

Task families: synthetic context switching, delayed recall with distractors, multi-step dependency following, compositional generalization, shared-operation tasks, and sequential learning.

Controls:
- Dense network with matched parameter budget.
- Independent clouds.
- Shared substrate with fixed routing.
- Full state-conditioned routing.
- No-state and no-sharing ablations.

Record commit SHA, configuration, dataset provenance, random seed, optimizer, updates, parameter budget, routing distribution, task metrics, wall-clock time, throughput, peak RAM/VRAM, and energy when reliable telemetry exists.

## Novelty discipline

Individual ingredients have substantial prior art. The potential contribution is the specific integration and training of state-conditioned routing, cross-cloud shared operators, and adaptive memory under measured resource constraints. A novelty claim requires systematic literature/patent review and direct experiments.
