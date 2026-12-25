# Architecture Decision Records

## ADR-0001 — Research-first
**Status:** Accepted. Build a controlled architecture prototype before a production language model. Isolate context routing, parameter sharing, and adaptive resource claims.

## ADR-0002 — PyTorch reference implementation
**Status:** Accepted. Use Python/PyTorch for model definition, autograd, profiling, and experiments. Defer Rust/Vulkan kernels until profiling identifies stable bottlenecks.

## ADR-0003 — Four initial clouds
**Status:** Accepted for M1. Begin with linguistic, conceptual, planning, and memory interfaces. These names are experimental roles, not claims of capabilities.

## ADR-0004 — Recurrent state
**Status:** Accepted for M1. Start with GRUCell and compare no-state and alternative state-space baselines later.

## ADR-0005 — Top-2 baseline
**Status:** Accepted for M1. Start with Top-2 routing across four clouds; compare Top-1, Top-3, dense, and adaptive policies.

## ADR-0006 — Explicit parameter sharing
**Status:** Accepted. Instantiate shared operators once and pass references to clouds. Keep adapters separate and count unique parameters.

## ADR-0007 — External long-term memory deferred
**Status:** Accepted for M1. Validate recurrent working state before adding persistent stores and vector search.

## ADR-0008 — Hardware claims require measurement
**Status:** Accepted. CPU is the correctness baseline; GPU/Vulkan acceleration is experimental. Measure execution, dispatch, and data-transfer costs.
