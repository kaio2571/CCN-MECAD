# M1 Implementation Notes

## Implemented
- Shared substrate is owned by the top-level model and computed once per sequence.
- GRUCell-based contextual state is updated left-to-right and can be carried into a subsequent chunk.
- Four clouds expose a common token-level interface.
- Router selects Top-K clouds independently for every token using shared features and recurrent state.
- Sparse dispatch gathers only token rows selected for each cloud.
- Selected outputs are combined with router weights and fused with the shared representation.
- A sequence-classification head supports end-to-end training.
- Synthetic data contains two episodes with a guaranteed task switch, payloads, distractors, and delayed task markers.
- DenseAllCloudsBaseline is parameter-identical to CCN-MECAD and evaluates every cloud for every token.
- IndependentCloudBaseline removes the shared substrate as an architectural ablation.
- Routing analysis reports task-conditioned assignments, probabilities, entropy, and normalized mutual information.
- Tests cover gradients, state carry, context-switch generation, routing diagnostics, and exact dense/sparse parameter count.

## Deliberate limitations
- The first prototype is a sequence classifier, not a conversational language model.
- The memory cloud reads a small trainable latent slot bank, not persistent episodic or semantic memory.
- Cloud labels denote experimental roles; specialization must be demonstrated by routing and task results.
- Sparse Top-K dispatch may not be faster on every device.
- Active parameter counts do not equal resident VRAM.
- GPU training depends on the installed PyTorch backend; Vulkan support is not assumed.
- The independent-cloud ablation is not parameter matched. Its actual parameter count is reported.
- Mutual information between task and selected cloud is a diagnostic, not proof of useful expertise.

## Reproduction

\`\`\`bash
python scripts/run_smoke_test.py
pytest -q
python scripts/compare_baselines.py --device cpu --steps 300 --samples 4096 --batch-size 32 --seeds 42,43,44,45,46
\`\`\`

Record hardware, software versions, commit SHA, seeds, and configuration with benchmark results.

## Acceptance status
The core tests and smoke test passed in GitHub Actions. A prior baseline-comparison smoke test also passed. The expanded delayed-instruction benchmark and routing-analysis changes require their own CI run. M1 scientific acceptance remains pending multi-seed performance, specialization, and target-hardware measurements.
