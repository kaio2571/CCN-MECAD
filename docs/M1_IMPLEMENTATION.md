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
- DenseAllCloudsBaseline is parameter-identical to CCN-MECAD. It computes every cloud for every token, then retains the same Top-K outputs and weights as the sparse model.
- IndependentCloudBaseline removes the shared substrate as an architectural ablation.
- Routing analysis reports task-conditioned assignments, probabilities, entropy, and normalized mutual information.
- Tests cover gradients, state carry, context-switch generation, routing diagnostics, dense/sparse output equivalence, and exact parameter-count matching.

## Automated validation

GitHub Actions run 7 (commit 855053168313148bf3ebf40b53e896619df5aa54) completed successfully:
- Python source compilation: passed.
- Test suite: **16 passed**.
- Model smoke test: passed.
- Baseline comparison smoke test: passed.

The CI baseline run uses one seed and two optimizer steps. Its accuracy, routing, and latency values are smoke-test diagnostics only; they are not scientific evidence of learned specialization or speedup.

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

The M1 implementation and CPU CI are validated. M1 scientific acceptance remains pending the full multi-seed experiment, stable task-conditioned specialization analysis, context-state ablations, and target-hardware measurements. No efficiency or superiority claim is made yet.
