# Partition & Block MobileViT-v1 Small — ImageNet-1k 256x256

Independent experiment; the baseline directory and mentor repository are untouched. The split is after the original stem: client/split `[B,16,128,128]`. The trusted client extracts centered `[B,16,42,42]`; the ordinary server sees the full `[B,16,128,128]` tensor with that region replaced by a learned, input-independent per-channel fill. The attacker-visible interface is `attacker_visible_features()`.

The protected encoder is the pinned P&B implementation shape: four 3x3 convolutions, GroupNorm/GELU after each, stride-2 reductions on convolutions 2 and 3, adaptive 2x2 pooling, and a 256-D projection. Widths are 16→32→64→128→128. Its parameter count does not depend on mask side. Ordinary MobileViT-S stages layer_1 through expansion remain unchanged, followed by a 256-D projection. Fusion follows the pinned implementation: concat 256+256, then 512→512→256→1000 with ReLU and dropout in the merging block.

Mentor source commit: `0c0dc8cc46b1241ad0f1ecd1d2a756042ec58677`. This implementation uses the current repository encoder rather than the earlier paper encoder. The GPU trusted/untrusted boundary is simulated by separate tensors in one process; it is not TEE deployment. No reconstruction attack, block shuffling, or alternate geometry is included.

Training preserves the baseline dataset revision, preprocessing, 100 epochs, AdamW, warmup/cosine schedule, BF16, EMA 0.9995, effective batch 1024, atomic checkpoints, RNG/state restoration, metrics reconciliation, and Slurm signal handling. Physical batch and accumulation remain configurable; defaults should be benchmarked before production. Production outputs are isolated under `full_100epoch/`.

The verified Polaris dataset location is the documented default; set `DATASET_ROOT` to use another prepared copy with the same dataset identity and revision.

The MobileViT-S backbone retains the existing experiment's CVNets-style initialization (Kaiming-normal fan-out convolutions, explicit normalization initialization, and normal(0, 0.01) linear/attention projections). The mentor P&B MobileNetV1 encoder uses PyTorch's module-default initialization, but that policy is not substituted into the MobileViT backbone: preserving the audited MobileViT baseline initialization is an intentional backbone-specific adaptation. The protected encoder itself retains the mentor implementation's default PyTorch initialization.
