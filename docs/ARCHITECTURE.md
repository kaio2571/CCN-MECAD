# Architecture Specification

## Design intent

CCN-MECAD investigates one neural system composed of specialized functional clouds and shared neural operations. The clouds are modules in one trainable computation graph, not separate models or agents.

Biological inspiration is limited to functional specialization, integration, recurrent dynamics, and adaptive connectivity. This is not a claim of biological equivalence, emotion, consciousness, or subjective experience.

## Components

### Shared Neural Substrate (SNS)
Provides common representation spaces and reusable operators. Shared modules must be registered once, not deep-copied into each cloud. Parameter accounting must distinguish shared and cloud-specific parameters.

### Context State Network (CSN)
Updates a bounded recurrent state from current input, prior state, and task signal. Initial candidate: GRUCell. The state is a learned computational summary, not an emotion label.

### Contextual Clouds
Initial experimental roles:
- Linguistic: sequence and token transformations.
- Conceptual: relational and compositional transformations.
- Planning: ordered subgoal and transition transformations.
- Memory: memory query/key/value transformations.

Each cloud accepts a common dimensional interface, returns representations and optional diagnostics, and exposes parameter and compute accounting.

### Dynamic Neural Router (DNR)
Consumes current representation, context state, and optional task embedding. Returns routing scores, selected indices, weights, and load-balancing statistics.

Failure modes to test: router collapse, forced uniform routing, routing overhead, and sparse-kernel inefficiency.

### Memory
M1 uses in-model working state. Episodic and semantic stores are deferred until context and routing are validated. Later memory retrieval must be evaluated for relevance, precision, recall, latency, and stale/conflicting records.

### Integration
Selected cloud outputs are fused in a common representation space. Compare weighted sum against concatenation plus projection.

## Processing cycle
1. Encode input.
2. Update contextual state.
3. Compute routing scores.
4. Select active clouds.
5. Execute selected cloud transformations and shared operators.
6. Integrate outputs.
7. Produce task output.
8. Update state and record metrics.

Compare per-token, per-chunk, and per-task routing; per-token routing may add dispatch overhead.

## Parameter-sharing candidates
- Shared base operator invoked by all clouds.
- Shared low-rank projection plus cloud-specific adapters.
- Shared normalization or feature transformation.
- Learned cross-cloud communication bottleneck.

Dynamic module merging is deferred until baseline sharing is stable.

## Open questions
- Should state update per token, chunk, or task?
- How represent goals?
- Which regularizer prevents router collapse without forced equal use?
- Can shared operators reduce parameters without negative transfer?
- Does adaptive routing improve actual latency on target hardware?
- Which memories should be differentiable or external?
- How can structural plasticity be made safe and reversible?
