# M1 Implementation Notes

## Implemented in the initial M1 commit

- A single shared substrate is owned by the top-level model and computed once per sequence.
- A GRUCell-based context state is updated left-to-right and can be carried into a subsequent chunk.
- Four cloud implementations expose a common token-level interface.
- The router selects Top-K clouds independently for every token using both shared features and recurrent state.
- Dispatch gathers only token rows selected for each cloud; unselected cloud modules are not called for those rows.
- Selected outputs are combined with their router weights and fused with the shared representation.
- A sequence-classification head and deterministic synthetic context-switching task provide a first end-to-end training target.
- Tests cover dimensions, gradients, recurrent state carry, Top-K selection, and unique parameter registration.

## Deliberate limitations

- The first prototype is a sequence classifier, not a conversational language model.
- The memory cloud reads a small trainable latent slot bank. It is not yet persistent episodic or semantic memory.
- The four cloud labels describe experimental roles. Their cognitive specialization must be demonstrated by routing and task results.
- Top-K dispatch is sparse at the module-call level, but may not be faster than dense execution on every device.
- Active parameter counts do not equal resident VRAM usage.
- GPU training is opt-in and depends on the installed PyTorch build. Vulkan support is not assumed.

## Reproduction

Install the project and development dependencies, run the smoke test, then run pytest. The synthetic training script provides a short architecture-learning experiment. Record hardware, software versions, commit SHA, seed, and configuration with benchmark results.

## M1 acceptance status

Implementation code and tests are now present. M1 is not considered experimentally accepted until the test suite and training run have actually been executed on a recorded environment and the dense/independent-cloud baselines have been compared.
