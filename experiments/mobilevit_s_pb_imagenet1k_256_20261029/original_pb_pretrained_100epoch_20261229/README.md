# Original P&B MobileViT-Small — Pretrained 100-Epoch Training

This experiment compares the original epoch-93 P&B architecture with the completed revised Architecture B under the same 100-epoch pretrained training recipe. The original architecture has 6,128,984 trainable parameters and uses ImageNet-1k at 256×256. Validation uses the intact model and excludes the protected-feature replacement test. The model is a custom standalone PyTorch implementation based on Apple's official MobileViT-v1 Small configuration. The stem and ordinary backbone load the independently trained baseline EMA weights. The P&B-specific parameters start fresh under the historical constructor's initialization. See the pinned references. [Apple ML-CVNets](https://github.com/apple-aiml-research/ml-cvnets/tree/9b4d544e46011407dc12cde3735422b5eb8dc265) ? [Original Partition & Block](https://github.com/DrVoyager/PartitionAndBlock/tree/0c0dc8cc46b1241ad0f1ecd1d2a756042ec58677)

| Read next | Contents |
|---|---|
| [Historical audit](ORIGINAL_PB_SOURCE_AUDIT.md) | Exact job 24660 architecture, checkpoint evidence and training gate |
| [Architecture B audit](ARCHITECTURE_B_SOURCE_AUDIT.md) | Frozen source and successful training recipe |
| [Three-way comparison](EXPERIMENT_COMPARISON.md) | Architecture, training settings and interpretation |
| [Initialization](PRETRAINED_INITIALIZATION.md) | Provenance, checksums and full tensor mapping |
| [Verification](VERIFICATION.md) | Local checks and pending Polaris preflight |
| [Change summary](CHANGE_SUMMARY.md) | Porting choices and review diff |

## Review and preflight

The production recipe is [experiment_config.json](experiment_config.json). The trainer verifies the effective recipe against that file. The dedicated Slurm launcher starts a fresh run at epoch/update 0 or resumes the latest completed epoch of the same experiment. It checks the source manifest and Slurm cluster name. FP32, the 100-epoch schedule and the complete validation protocol are defined in the recipe.

Proposed Polaris location

```text
/home/hlpootheri/mobilevit_s_pb_imagenet1k_256_20261029/original_pb_pretrained_100epoch_20261229
```

After review and deployment, run this read-only preflight from the new experiment root. It checks the manifest, 42 expected shards, declared split sizes, configuration and actual baseline transfer without opening a training run. The complete ImageNet data remain at the configured scratch path.

```bash
sha256sum -c SOURCE_MANIFEST.sha256
bash -n source/train_original_pb.sbatch
/home/hlpootheri/.conda/envs/partitionblock/bin/python -B source/train_pretrained.py --dry-run --run "$PWD/runs/original_pb_seed42"
```

The fresh launcher runs a tiny isolated GPU compatibility check before starting the production process at epoch and update zero. The same 100-epoch schedule can continue across separately approved 24-hour allocations.

```bash
mkdir -p logs
sbatch --output=logs/slurm-%j.out --error=logs/slurm-%j.err source/train_original_pb.sbatch fresh --approved-training
# On a later allocation, after verifying latest.json and the queue
sbatch --output=logs/slurm-%j.out --error=logs/slurm-%j.err source/train_original_pb.sbatch resume --approved-training
```

The run writes immutable epoch checkpoints to `runs/original_pb_seed42/checkpoints/` and calibrated exports to `runs/original_pb_seed42/inference/`. The run root holds its configuration, tensor mapping, history, and latest pointer. Resume uses the recorded architecture, software and device identity, recreates the epoch sampler, and restores model, EMA, AdamW, LR progress and RNG. A failure before the first saved epoch requires reviewing the startup logs and using a fresh output path. Each later allocation starts at the next full epoch.

The archive stores source, tests and metadata. See [requirements_polaris.txt](requirements_polaris.txt) for observed dependency versions. The current GPU resource policy, memory usage and signal handling should be confirmed on a separately authorized Polaris preflight.
