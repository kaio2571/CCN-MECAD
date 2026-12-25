# Architecture Specification

## Design intent

CCN-MECAD investigates one neural system composed of specialized functional clouds and shared neural operations. The clouds are modules in one trainable computation graph, not separate models or agents.

Biological inspiration is limited to functional specialization, integration, recurrent dynamics, and adaptive connectivity. This is not a claim of biological equivalence, emotion, consciousness, or subjective experience.

## Components

### Shared Neural Substrate (SNS)
Provides common representation spaces and reusable operators. Shared modules are registered once, not copied into each cloud. Parameter accounting distinguishes shared and cloud-specific parameters.

### Context State Network (CSN)
Updates a bounded recurrent state from current input and prior state. The initial implementation uses GRUCell. The state is a learned computational summary, not an emotion label.

### Contextual Clouds
Initial experimental roles:
- Linguistic: sequence and token transformations.
- Conceptual: relational and compositional transformations.
- Planning: ordered subgoal and transition transformations.
- Memory: associative retrieval and memory-conditioned transformations.

Each cloud accepts the common token-level interface and returns representations.

### Dynamic Neural Router (DNR)
The M2 router consumes shared features and optional CSN state. A recurrent GRU state connects decisions across sequence positions. It returns scores, probabilities, Top-K preferences, actual assignment masks, normalized assignment weights, load statistics, load-balance loss, and router z-loss.

Two routing strategies are available:
- `top_k`: each token selects a fixed number of clouds.
- `expert_choice`: each cloud selects a capacity-limited set of tokens; tokens can receive different numbers of cloud assignments or none.

The recurrent router is inspired by RMoE but changes its recurrence axis from consecutive MoE layers to token positions in a sequence.

### Adaptive associative memory
A bounded surprise-gated key/value bank reads prior sequence content and updates one ring-buffer slot per token. It is available to the MemoryCloud alongside the learned latent slot bank. State is transient unless explicitly carried between chunks.

This component is inspired by test-time neural-memory research such as Titans, but is not a Titans reproduction and is not a persistent external episodic store.

### Integration
Selected cloud outputs are weighted and fused with the shared representation. Tokens that receive no Expert Choice assignment retain the shared residual path.

## Processing cycle
1. Encode input.
2. Compute shared representation.
3. Update contextual state.
4. Update recurrent routing state and compute cloud scores.
5. Select clouds using Top-K or Expert Choice.
6. Read/update bounded associative memory.
7. Execute assigned cloud transformations.
8. Integrate assigned outputs with the shared residual.
9. Produce task output and return context, router, and memory states.

## Parameter-sharing candidates
- Shared base operator invoked by all clouds.
- Shared low-rank projection plus cloud-specific adapters.
- Shared normalization or feature transformation.
- Learned cross-cloud communication bottleneck.

Dynamic module merging is deferred until baseline sharing is stable.

## Open questions
- Should state and routing update per token, chunk, or task?
- Does the recurrent routing state improve held-out context-switch tasks?
- Which router strategy offers the best quality/compute tradeoff?
- Does surprise-gated associative memory improve delayed recall versus static slots and CSN alone?
- Which regularizer prevents router collapse without forcing semantically meaningless uniform use?
- Does adaptive routing improve actual latency on target hardware?
- How can structural plasticity be made safe and reversible?
