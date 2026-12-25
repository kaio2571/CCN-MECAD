# Research Plan

## Research question

Can a neural architecture combining recurrent contextual state, specialized clouds, shared neural operators, recurrent sparse routing, and adaptive associative memory improve capability per parameter or per measured compute over matched dense and modular baselines?

## Hypotheses
- **H1:** state-conditioned recurrent routing improves context-switch tasks over an input-only router.
- **H2:** shared operators reduce total parameters versus independent clouds while preserving performance on tasks with overlapping primitives.
- **H3:** cloud-specific paths develop measurable and causally useful task preferences under multi-task training.
- **H4:** recurrent state improves delayed recall and multi-step performance over a no-state ablation.
- **H5:** surprise-gated associative memory improves retrieval of earlier sequence information over static latent slots and CSN alone.
- **H6:** Expert Choice offers a better quality/compute trade-off than token-choice Top-K on some task distributions.
- **H7:** conditional execution can reduce measured compute or energy at bounded quality loss. Wall-clock improvement is not assumed.

Each hypothesis must be tested against a null result. Do not change benchmark definitions after observing results without recording the change.

## Literature map

These works motivate individual components; they do not establish that the complete CCN-MECAD combination is novel or effective.

1. **Layerwise Recurrent Router for Mixture-of-Experts** (Qiu et al., ICLR 2025). https://proceedings.iclr.cc/paper_files/paper/2025/hash/250a6c6a7a7216f5dec1364e9a93abf4-Abstract-Conference.html
   - Motivation: recurrently connect routing decisions. Our recurrence operates over sequence positions rather than MoE layers.
2. **Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity** (Fedus et al., JMLR 2022). https://jmlr.org/papers/v23/21-0998.html
   - Motivation: sparse routing, load balancing, and router z-loss.
3. **Mixture-of-Experts with Expert Choice Routing** (Zhou et al., NeurIPS 2022). https://proceedings.neurips.cc/paper_files/paper/2022/hash/2f00ecd787b432c1d36f3de9800728eb-Abstract-Conference.html
   - Motivation: cloud/expert chooses a capacity-limited token bucket.
4. **From Sparse to Soft Mixtures of Experts** (Puigcerver et al., ICLR 2024). https://proceedings.iclr.cc/paper_files/paper/2024/hash/79fea214543ba263952ac3f4e5452b14-Abstract-Conference.html
   - Motivation: differentiable soft token-slot mixing. Not implemented in M2; it is a distinct alternative, not equivalent to softmax weights over Top-K.
5. **DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models** (Dai et al., ACL 2024). https://aclanthology.org/2024.acl-long.70/
   - Motivation: finer expert segmentation and shared experts. Our SNS is related in the principle of sharing computation, but is architecturally different.
6. **Titans: Learning to Memorize at Test Time** (Behrouz, Zhong & Mirrokni, NeurIPS 2025). https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html
   - Motivation: adaptive long-term neural memory. Our bounded surprise-gated associative memory is an inspiration-based simplification, not an implementation of Titans.
7. **Mamba-2: Transformers are SSMs** (Dao & Gu, 2024). https://arxiv.org/abs/2405.21060
8. **Modular Networks: Learning to Decompose Neural Computation** (Andreas et al.). https://arxiv.org/abs/1806.04365

## Experimental design

Task families: synthetic context switching, delayed recall with distractors, multi-step dependency following, compositional generalization, shared-operation tasks, and sequential learning.

Controls:
- Dense network with matched parameter budget.
- Dense-all-clouds control with the same cloud assignments.
- Independent clouds without the shared substrate.
- Top-K versus Expert Choice.
- Router without CSN context.
- No recurrent routing-state ablation.
- Static latent memory versus adaptive associative memory.
- Marker-blind and held-out task-composition tests to distinguish useful specialization from direct task-ID leakage.

Record commit SHA, configuration, dataset provenance, random seed, optimizer, updates, parameter budget, routing distribution, assignment coverage, task metrics, wall-clock time, throughput, peak RAM/VRAM, and energy when reliable telemetry exists.

## Novelty discipline

Individual ingredients have substantial prior art. The potential contribution is the specific integration and training of state-conditioned routing, cross-cloud shared operators, and adaptive memory under measured resource constraints. A novelty claim requires systematic literature/patent review and direct experiments.
