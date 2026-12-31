# Three-way comparison

Historical settings below refer to the job that finished epoch 93. See the historical audit for its inherited earlier settings.

| Property | Historical original P&B ? job 24660 | Completed revised Architecture B | New original P&B pretrained |
|---|---|---|---|
| Trainable parameters | 6,128,984 | 6,293,848 | 6,128,984 |
| Stem, split | 3?16 stride 2 Conv-BN-SiLU, post-stem | Same | Same |
| Crop and fill | Central 42?42, learned 16-channel fill | Same | Same |
| Protected CNN | Width 1, channels 32/64/128/128, GroupNorm and GELU | Same | Same |
| Protected pooling and projection | 2?2, 512?256 | 3?3, 1152?256 | 2?2, 512?256 |
| Protected initialization | Historical constructor defaults | Separate protected seed, zero projection bias | Historical constructor defaults |
| Ordinary path | Masked Small backbone, 640?256 after global pooling | Same | Same |
| Fusion and classifier | Concatenate, 512?512?256?1,000, ReLU/dropout .3 | Independent affine LayerNorm(256) before same concatenation and classifier | Historical concatenation and classifier |
| Model gating | No trainable architecture gate | Same | Same |
| Training gate | Pilot and stagnation policy enabled, ended at epoch 93 | Fixed horizon with walltime stops | Fixed horizon with walltime stops |
| Initialization | Scratch-origin, resumed from epoch 84 for job 24660 | Baseline epoch-169 EMA direct backbone initialization | Same baseline and transfer |
| Dataset | ImageNet-1k, prepared 256?256 and pinned revision | Same | Same |
| Horizon | 200 epochs, 250,200 scheduled updates | 100 epochs, 125,100 updates | Same as B |
| Batch and accumulation | 32 ? 32 at epoch 93, derived from initial 2 ? 512 | 32 ? 32 | Same as B |
| Seed, workers and precision | 42, 4, FP32 at epoch 93 | 42, 2, FP32 | Same as B |
| Optimizer, smoothing, clipping | AdamW .01, smoothing .1, global clip 1 at epoch 93 | AdamW .01, smoothing .1, global clip 1 | Same as B |
| Schedule | Single warmup/cosine, 3,000 warmup updates, base LR .0002?.002?.0002, multiplier .1 during this resumed job | Warmup 1,251. Backbone .00002?.0002?.00001. New layers .0001?.001?.00005 | Same as B |
| EMA | Whole model .9995 | Whole model .9995 | Same as B |
| Calibrated evaluation | Separate raw and EMA, fixed 16,384 train images, full 50,000 validation | Same, batch 32, two calibration workers | Same as B |
| Extra branch intervention | Historical validation used intact model | Additional protected-feature reference evaluation | Validation uses intact model |
| Other diagnostics | Batch/gradient metrics and paired pilot records | Embedding RMS and sampled branch norms | Same non-interventional diagnostics as B |
| Checkpointing | Latest complete state, distinct raw and EMA inference artifacts, training gate state | Immutable per-epoch resume files, latest and best pointers, calibrated exports | Same as B, separate run and manifest |
| Slurm | Polaris, one GPU, four CPUs, 16 GB, up to 24 h, signal 120 s | Polaris GPU, basic account/QoS, one GPU, four CPUs, 4 GB, up to 24 h, signal 900 s | Same as B planned |
| Measured best or final top-1 | Epoch 93 raw 30.230%, EMA 29.950% | Best raw 71.158%, best EMA 71.160% | Pending training |

**Intentional architectural restoration.** Pool 2?2, narrower protected projection, historical branch initialization and original fusion. The 164,864-parameter reduction consists of 163,840 projection weights and 1,024 normalization parameters. The 4,937,632-parameter ordinary backbone remains the same.

**Intentional evaluation change.** Only ordinary intact-model validation and calibrated raw and EMA exports remain. No training objective or branch forward pass changed. The comparison tests the bundle of original versus revised architecture and initialization for new branches. It cannot isolate any one change.

**Operational changes.** Standalone source bundle, independent run path and checkpoint identity, verified recipe, pretrained loader compatibility, trimmed historical CLI and explicit same-run position guards. Neither a reviewed code recipe nor CPU results establish Polaris throughput or accuracy.
