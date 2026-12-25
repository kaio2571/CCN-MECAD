# M2 Implementation Notes

## Scope

M2 adds three mechanisms while retaining the M1 shared substrate, four functional clouds, contextual GRU state, sequence-classification task, and CPU-first validation:

1. Recurrent routing state across sequence positions.
2. Capacity-limited Expert Choice as an alternative to token-choice Top-K.
3. Surprise-gated bounded associative memory that can be carried across chunks.

The architecture remains an experimental sequence classifier, not an autoregressive language model or a persistent conversation-memory service.

## Integrated mechanisms

### Recurrent Dynamic Neural Router

The router now maintains its own GRU state. At each token position it receives the shared representation and, when enabled, the contextual state, updates routing history, and computes cloud scores from the current inputs plus recurrent routing state.

This is an adaptation inspired by Layerwise Recurrent Router (RMoE). RMoE connects routing decisions across MoE layers; this implementation connects decisions across sequence positions. It is related, not identical.

The router's final recurrent state is returned as `output.routing.final_state` and can be supplied to a subsequent chunk through `initial_router_state`.

### Expert Choice

`router_strategy: expert_choice` enables cloud-choice routing. Each cloud independently selects a capacity-limited token bucket. Therefore, a token can receive zero, one, or multiple cloud assignments. Tokens with no cloud assignment still retain the shared-substrate residual path.

The capacity is:

```text
ceil(token_count * active_clouds / num_clouds * capacity_factor)
```

The model exposes the actual `assignment_mask` and normalized `assignment_weights`. Per-token `indices` and `weights` remain diagnostic Top-K preferences; they are not the executed assignment in Expert Choice mode.

This is a capacity-limited implementation of the Expert Choice principle, not a claim of exact reproduction of the original distributed Transformer implementation.

### Router regularization

The router returns:
- Switch-style load-balance auxiliary loss, based on routing importance and observed assignment load.
- Router z-loss, calculated from squared log-sum-exp router logits.

Training scripts use configurable weights from the `router` section of the YAML configuration.

### Surprise-gated associative memory

`SurpriseGatedAssociativeMemory` maintains a bounded key/value bank during sequence processing:
- Queries retrieve from valid prior slots.
- A normalized prediction/retrieval discrepancy acts as a surprise signal.
- The surprise signal modulates a learned write gate.
- Writes use a bounded ring pointer and update only one slot per token.
- Memory reads are supplied to the MemoryCloud in addition to its trainable latent slots.

Memory state is transient by default. To continue memory across chunks, pass `output.final_memory_state` as `initial_memory_state`. Use `.detach()` when a training boundary should stop backpropagation through earlier chunks.

This is a compact Titans-inspired associative-memory experiment, not an implementation of Titans' test-time gradient-trained neural memory.

## Configuration

```yaml
model:
  router_state_dim: 64
  router_strategy: top_k
  router_use_context: true
  expert_choice_capacity_factor: 1.25
  adaptive_memory_enabled: true

router:
  strategy: top_k
  capacity_factor: 1.25
  use_context: true
  load_balance_weight: 0.01
  z_loss_weight: 0.001
```

Use Expert Choice without changing source code:

```bash
python scripts/train_synthetic.py --device cpu --router-strategy expert_choice
python scripts/compare_baselines.py --device cpu --router-strategy expert_choice --seeds 42,43,44,45,46
```

Compare against Top-K using separate report files:

```bash
python scripts/compare_baselines.py --device cpu --router-strategy top_k --output results/m2_topk.json
python scripts/compare_baselines.py --device cpu --router-strategy expert_choice --output results/m2_expert_choice.json
python scripts/compare_baselines.py --device cpu --disable-router-context --output results/m2_no_context_router.json
```

## Validation requirements

- Top-K and Expert Choice: finite losses and gradients.
- Expert Choice: per-cloud selected-token count equals the configured capacity.
- Dense/sparse equivalence: same assignment mask, weights, and logits for identical initialization and evaluation inputs.
- Chunk continuity: contextual state, router state, and associative-memory state can be explicitly carried.
- Metrics: task accuracy, median/p95 latency, assignment coverage, assignments per token, per-cloud load, routing entropy, memory surprise, parameter count, and target-device memory/time.

The CI smoke benchmark uses very few updates and is only an execution check. Full multi-seed experiments are required before performance claims.

## Research limitations

- Router recurrence is across sequence positions, not across Transformer layers.
- Expert Choice capacity and token assignment semantics are not identical to a distributed Expert Choice Transformer.
- The associative memory is bounded and sequence-local unless state is explicitly carried; it is not a persistent episodic store.
- The surprise signal is a learned-system heuristic, not a model of biological surprise or subjective experience.
- Soft MoE token-slot mixing is not implemented. It remains a separate research branch because its slot construction and dispatch semantics differ from weighted Top-K.
- No specialization claim follows from mutual information alone. Use controlled task interventions, marker ablations, and held-out task compositions.
- CPU results do not establish speed on the RX 5700 XT. Profile the full path before any hardware acceleration claim.
