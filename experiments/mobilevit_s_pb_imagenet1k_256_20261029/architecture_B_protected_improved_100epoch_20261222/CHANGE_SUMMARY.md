# Review changes from the five-architecture screening snapshot

| File | Change and purpose | Risk or verification |
|---|---|---|
| `source/architecture_b.py` | New B factory and branch-normalized fusion. Keeps the original MLP and uses separate affine LayerNorm at its two inputs. | Scale normalization could amplify weak signals. Original fusion remains available. |
| `source/train_pretrained.py` | B-only trainer, explicit fusion mode, 100-epoch schedule, model-only teacher initialization, strict same-run compatibility and non-writing dry-run. | Historical 200-epoch checkpoints are incompatible by design. GPU continuation needs a bounded check. |
| `source/pretrained_weights.py` | Retained exact, hash-checked teacher mapping. Trainer uses the direct policy. | Only allowlisted backbone state is copied; no teacher optimizer or counters. |
| `source/mobilevit_pb.py` | Frozen routing and protected encoder dependency. | Checks cover mask invariance and correct crop. |
| `source/calibrated_evaluation.py`, `source/numerical_safety.py`, `source/train_imagenet1k.py` | Frozen evaluation, numerical and trainer-helper dependencies. | Existing export and finite-state tests are included. Use the new entry point for B100. |
| `source/diagnose_screen_b.py` | Read-only historical embedding summaries, mean replacement, shuffled embeddings, prediction changes, CE, and optional train-only linear probe. | Sampled results are descriptive. Full shuffled/replacement and probe comparisons remain optional. |
| `source/test_architecture_b.py` | Transfer, architecture, gradient, LR and checkpoint tests against the real teacher. | CPU verifies data structures and save/reload; CUDA execution is separate. |
| `source/train_b100.sbatch` | Prepared 24-hour launcher with explicit fresh/resume mode and frozen source verification. | Require reviewed resources and explicit authorization before submission. |
| `source/pilot_gate.py` | Historical helper included for the conditional imports in the frozen training dependency. | The B100 entry point does not activate the historical pilot policy. |
