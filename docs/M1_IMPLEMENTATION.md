# M1 Implementation Notes

## Implemented
- A single shared substrate is owned by the top-level model and computed once per sequence.
- A GRUCell-based context state is updated left-to-right and can be carried into a subsequent chunk.
- Four cloud implementations expose a common token-level interface.
- The router selects Top-K clouds independently for every token using both shared features and recurrent state.
- Dispatch gathers only token rows selected for each cloud; unselected cloud modules are not called for those rows.
- Selected outputs are combined with router weights and fused with the shared representation.
- A sequence-classification head and deterministic synthetic context-switching task provide an end-to-end training target.
- A dense recurrent baseline and an independent-cloud baseline are available for controlled comparisons.
- The comparison runner records parameter count, training time, validation accuracy, inference latency, and accelerator memory when available.
- Tests cover dimensions, gradients, recurrent state carry, Top-K selection, parameter uniqueness, and baseline compatibility.

## Deliberate limitations
- The first prototype is a sequence classifier, not a conversational language model.
- The memory cloud reads a small trainable latent slot bank. It is not persistent episodic or semantic memory.
- The four cloud labels describe experimental roles. Their cognitive specialization must be demonstrated by routing and task results.
- Top-K dispatch is sparse at the module-call level, but may not be faster than dense execution on every device.
- Active parameter counts do not equal resident VRAM usage.
- GPU training is opt-in and depends on the installed PyTorch build. Vulkan support is not assumed.
- The three baseline architectures are not yet automatically parameter-matched; the comparison report makes parameter counts explicit.

## Reproduction
Install the project and development dependencies, run the smoke test and pytest, then run:

```bash
python scripts/train_synthetic.py --device cpu --steps 300
python scripts/compare_baselines.py --device cpu --steps 100
```

Record hardware, software versions, commit SHA, seed, and configuration with benchmark results.

## M1 acceptance status
The core tests and smoke test passed in GitHub Actions. Baseline classes and a comparison runner are implemented and included in CI smoke validation. M1's scientific acceptance remains pending a recorded full baseline experiment, specialization analysis, and benchmark on the target hardware. No efficiency or superiority claim is made yet.
