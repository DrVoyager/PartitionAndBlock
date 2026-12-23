# Polaris verification, December 22, 2026

The Polaris Open OnDemand browser shell was authenticated. Slurm accounting
reported the historical five-architecture job 26200 as `COMPLETED`,
elapsed `13:53:33`, exit `0:0`. The queue check showed no active jobs for
the account. Read-only checks verified the five-architecture source against
its original manifest and the historical B epoch-5 resume checkpoint
against SHA-256
`9a33fbe1f41ed15548278a5bdc1992563b1108f05176d1a9ca042ae53c009770`.
Both calibrated inference exports were independently checksum-checked and
reloaded for the diagnostic.

The cached dataset manifest matches ImageNet-1k 256×256 revision
`1bd0400450249a7fe90c0aece37d0d03e7ea956a`. It reports 1,281,167 train
and 50,000 validation images across 40 and 2 parquet shards, respectively.
Both dry runs used the actual baseline epoch-169 EMA file at the path
recorded in the README and its verified SHA-256.

| Check | Outcome |
|---|---|
| Architecture B CPU test suite, 4 tests | Pass. Exact 309-tensor mapping and finite teacher values in both modes, shape/routing checks including unchanged masked ordinary input under a changed center, finite branch gradients, LR membership and endpoints, optimizer/EMA round trip and rejection of incompatible fusion. |
| Calibration CPU test suite, 7 tests | Pass. Reload reproduces reported accuracy and preserves training buffers/RNG, exact next Adam update across resume, dropout disabled, failed calibration leaves RNG/artifact state consistent, best-manifest integrity, reproducible calibration sampler, small trainer export/restart path. |
| Numerical safety CPU test suite, 8 tests | Pass. Rejected bad checkpoints and unsafe saves, rejected nonfinite gradients before Adam writes, clipped large finite gradients, rejected invalid validation/BN/clipping settings, rejected incompatible recovery policy, accepted compatible legacy recovery. |
| LayerNorm dry run | Pass. 309 mapped tensors, 4,937,632 transferred trainable parameters, 6,293,848 total parameters, start epoch/update 0/0. |
| Original fusion dry run | Pass. Same transfer and start counters, 6,292,824 total parameters. |
| LR/accumulation and launcher checks | Pass. Both modes derive 1,251 updates/epoch from image count, physical batch and accumulation, with 125,100 total. Source checksums and `bash -n source/train_b100.sbatch` pass. |

Unit test result was **19 passed, 0 failed**, in 3.006 seconds. The verbose
log is in Polaris `reports/test_report.log`. The corresponding
`reports/dry_run_layernorm.json` and `reports/dry_run_original.json` files
include the complete effective recipes. These checks created no training
run directory and used no Slurm allocation.

## Open production checks

- Propose a separately authorized GPU pilot capped at two hours and one
  completed epoch. Check finite FP32 updates, clipping frequency, peak GPU
  allocation and host RSS at batch 32. Require both 50,000-image evaluation
  passes, two checksum-verified exports and an immutable resume checkpoint.
  Verify the reload exercises the full production B entry point and starts
  the next epoch with the expected optimizer update and LR. Confirm actual
  Slurm signal forwarding and the restart boundary before relying on it.
- The CPU round trips use small batches and fixtures where applicable.
  Full B GPU throughput, memory, end-to-end continuation across Slurm
  allocations and training stability over 100 epochs remain unmeasured.
  Resume currently matches the GPU model, CUDA/PyTorch versions and source
  hashes recorded at initialization, so confirm that future allocations
  can provide the same configuration.
- The diagnostic establishes underuse in historical B. A matched control
  would be required to determine whether LayerNorm improves protected
  contribution or overall accuracy. The optional frozen-feature probes
  have an implementation and compute estimate, but no results yet.
