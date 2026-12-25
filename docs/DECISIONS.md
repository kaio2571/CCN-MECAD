# Architecture Decision Records

## ADR-0001 — Research-first
**Status:** Accepted. Build a controlled architecture prototype before a production language model. Isolate context routing, parameter sharing, and adaptive resource claims.

## ADR-0002 — PyTorch reference implementation
**Status:** Accepted. Use Python/PyTorch for model definition, autograd, profiling, and experiments. Defer Rust/Vulkan kernels until profiling identifies stable bottlenecks.

## ADR-0003 — Four initial clouds
**Status:** Accepted. Begin with linguistic, conceptual, planning, and memory interfaces. These names are experimental roles, not claims of capabilities.

## ADR-0004 — Recurrent state
**Status:** Accepted. CSN uses GRUCell. M2 adds a separate recurrent router state across sequence positions; this differs from layerwise recurrence in RMoE.

## ADR-0005 — Multiple sparse routing strategies
**Status:** Accepted. Top-K remains the primary baseline. Expert Choice is an experimental capacity-limited alternative; neither strategy is assumed to be faster or more accurate.

## ADR-0006 — Explicit parameter sharing
**Status:** Accepted. Instantiate shared operators once and pass references to clouds. Keep adapters separate and count unique parameters.

## ADR-0007 — Adaptive associative memory
**Status:** Accepted for M2 as an experimental sequence-local component. Use a surprise-gated bounded key/value bank, with explicit state carry across chunks. Persistent external episodic/semantic stores remain deferred.

## ADR-0008 — Hardware claims require measurement
**Status:** Accepted. CPU is the correctness baseline; GPU/Vulkan acceleration is experimental. Measure execution, dispatch, memory, and transfer costs.

## ADR-0009 — Research inspiration is not reproduction
**Status:** Accepted. RMoE, Expert Choice, Switch Transformers, Soft MoE, DeepSeekMoE, and Titans motivate individual design choices. M2 is not a reimplementation of these complete models, and scientific novelty is not claimed.
