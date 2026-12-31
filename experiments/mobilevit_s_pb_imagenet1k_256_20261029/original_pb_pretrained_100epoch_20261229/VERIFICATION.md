# Verification ? December 31, 2026

Windows tests ran with Python 3.11.9, PyTorch 2.11.0+cpu, torchvision 0.26.0+cpu and NumPy 2.2.6 in a temporary virtual environment. The tests supplied the existing local staging copy of the trusted baseline checkpoint through `ORIGINAL_PB_TEST_TEACHER`. The supplied copy matched the pinned digest. No model checkpoint or dataset is stored in this experiment.

| Check | Result |
|---|---|
| CPU unit and integration suite | **17 passed, 0 failures, 0 skips** in 4.650 s |
| Historical model identity | Local historical source bytes equal the Polaris frozen file. Strict load into the historical architecture from the original epoch-93 checkpoint on Polaris. On Windows, fresh new model equals the historical constructor tensor for tensor with seed 42. Strict test weight transfer gives exactly equal logits on a deterministic 2?3?256?256 input. |
| Model forward and backward | 6,128,984 trainable params, exact split and fill, expected encoder and fusion dimensions, finite 2?1,000 logits and finite nonzero gradients in both branches and the learned fill. |
| Actual baseline checkpoint | Scoped weights-only load on Windows. All 309 tensors verified exactly, 213 params and 96 buffers. Shape/missing-tensor, incompatibility and wrong hash cases rejected. |
| Optimization | AdamW groups cover every trainable parameter once. LR endpoints and beyond-horizon rejection verified. Two complete gradient windows match manual accumulation, clipping, AdamW and EMA. Trailing microbatch does not update BN. |
| Checkpoint recovery | CPU fixture used the production run function, mocked device and small synthetic split. Separate recalibrated raw and EMA exports reproduced metrics after strict reload. Simulated low allocation time stopped at the saved boundary. Fresh/resume matched uninterrupted model and EMA tensor digests, even with dropout. Completed run could not advance past its fixture horizon. AdamW counters, sampler, schedule and configuration guards checked. |
| Calibration isolation | Source tensor checksum and random states preserved. Calibration reproducible, dropout inactive, invalid inputs rejected, artifact and best-pointer checksums enforced. |
| Source parity and absence checks | Reused model, calibration and numerical modules match their sources byte for byte. Retained data helpers and epoch loop match their archived ASTs. Runtime code contains no historical gate or reference-substitution evaluator. |
| CLI and launcher | Python syntax, CLI help, invalid epoch cap, Bash syntax, authorization guard and cluster guard passed. No submission. |
| Preservation | Completed Architecture B archive rechecked against its existing `SHA256SUMS`. Source and test writes were confined to this new experiment. Polaris inspection used the authenticated shell and read-only commands. |

To repeat Windows tests with an environment containing CPU PyTorch, torchvision and NumPy, point `PYTHONPATH` at `source`, set `ORIGINAL_PB_TEST_TEACHER` to the staged verified baseline file, and run `python -B -m unittest discover -s tests -v` from this directory. The test optionally writes a fresh mapping to the path supplied by `ORIGINAL_PB_MAPPING_REPORT`. The code bundle can run independently of the review worktree. The parity test optionally reads the original sibling model to compare exact output.

## Polaris preflight still pending

The existing scratch manifest was inspected on December 31 and reports the pinned ImageNet revision, 1,281,167/50,000 split sizes, 1,000 classes and 256?256 images. The proposed deployment path was absent. The Polaris scheduler reports cluster `cpp-hpc`. No files were staged to Polaris. Confirm the proposed resource limits, available H200, live interpreter and archive-compatible dependency versions during deployment.

The new trainer's read-only Polaris dry run, actual FP32 GPU update, production DataLoader, full ImageNet validation, peak host/GPU memory and Slurm continuation are pending. The model got no new training from this task. The local fixture establishes behavior of the copied training and recovery code under test conditions. It cannot establish full-scale memory, timing or final accuracy.
