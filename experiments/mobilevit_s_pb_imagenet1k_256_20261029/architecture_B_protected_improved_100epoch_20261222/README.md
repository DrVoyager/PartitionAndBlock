# Architecture B, 100-epoch mentor review

Architecture B keeps the width of A and retains nine spatial bins per channel
instead of four. It led the original screen's mean EMA top-1 in epochs 3–5 at
65.729%, with A at 65.631% and D at 65.638%. The researcher selected B for this
experiment. Its five-epoch score does not establish a capacity or accuracy
advantage for the revised model.

The proposed configuration adds independent affine LayerNorm modules just
before concatenation inside fusion. Each normalizes one 256-dimensional vector,
with initial scale 1, bias 0 and epsilon 1e-5. The historical 512→512→256→1000
classifier and its dropout are retained. The control uses `--fusion original`.
The model still routes the central 16×42×42 crop into the four protected CNN
layers (32, 64, 128, 128), then 3×3 adaptive pooling and the 1152→256 projection.
The ordinary backbone sees the center-filled stem and produces its own 256-vector.
Both embeddings meet only in the existing fusion stage. This code demonstrates
feature routing in one process.

| Model | Parameters |
|---|---:|
| Historical B / original fusion control | 6,292,824 |
| B with separate affine LayerNorm | 6,293,848 |

The 1,024 extra parameters are two pairs of 256-dimensional scale and bias
vectors. LayerNorm gives both embeddings a comparable scale before the MLP.
It can also amplify small, correlated variations, so compare against the
original fusion under a matched budget. Gate-based fusion, projected residual
fusion, separate branch adapters or LR, freezing, and an auxiliary objective
are deferred. Similar optimizer group membership for the new layers did not
prevent scale imbalance, but the historical run does not isolate why it arose.

## Provenance and recipe

The new trainer initializes from the epoch-169 baseline `ema_state_dict`
(historical validation 75.530% top-1):

```text
/home/hlpootheri/mobilevit_s_imagenet1k_256_20261025/full_300epoch/checkpoints/mobilevit_s_imagenet1k_best_ema.pth
SHA-256 f3104b4b69bc62a4f698b7eddbde50d5ed72360e97b76b3bf152f4853fa6e6e6
```

The strict map transfers 309 tensors, covering 4,937,632 trainable parameters.
It maps `stem → client`, `layer_1…5 → server_backbone.0…4` and
`expansion → server_backbone.5`, including the audited internal aliases.
Normalization buffers start from the teacher and adapt on P&B training inputs.
The protected encoder, ordinary projection, fusion classifier, and mask fill
start conventionally, with the original B protected projection bias set to
zero. The fresh P&B model itself seeds EMA. Epoch and update counters start at
zero, with fresh AdamW and data/RNG state.

An exact match is available for the ordinary backbone, while the protected CNN
has no compatible baseline block. The baseline stem takes RGB. Its first
inverted residual stage uses pointwise expansion and depthwise convolution,
unlike B's dense 3×3 convolutions. Slicing or linear composition of those
filters would discard learned channel semantics and nonlinearities. The
earlier classifier-SVD intervention targeted the ordinary projection and lost
the one-epoch comparison. A training-only feature adapter or teacher-guided
protected objective would be a separate fitted experiment; distillation
would add a new loss. Neither is part of this configuration.

- Dataset revision: `1bd0400450249a7fe90c0aece37d0d03e7ea956a`; one GPU, 256×256,
  batch 32, accumulation 32, effective 1,024, 1,251 updates per epoch.
- FP32 AdamW, weight decay 0.01, label smoothing 0.1, EMA 0.9995, clipping at
  pre-update global norm 1.0, seed 42, two training workers.
- Two LR groups. Backbone starts at `2e-5`, peaks at `2e-4`, ends at `1e-5`.
  New layers, including both LayerNorms, start at `1e-4`, peak at `1e-3`,
  end at `5e-5`. Warm up through update 1,251, then cosine decay through
  **update 125,100**. The short warmup and peak ratio carry forward the tested
  transfer recipe. The 100-epoch decay is faster than the screen's 200-epoch
  schedule and is a proposed choice, not an empirically optimized schedule.
- Full 50,000-image validation. Raw and EMA each get separate train-only BN
  calibration on 16,384 fixed training images with independent saved/reloaded
  inference artifacts. The raw training and EMA states retain original buffers.
- Immutable full checkpoint per completed epoch and independent best raw/EMA
  exports. Resume checks model, run, source hashes, optimizer groups and schedule.
  The checkpoint reconstitutes the metric history and latest pointer. Partial
  epochs restart from the latest completed update boundary.

## Verify on Polaris

The branch package keeps the screening-era helpers alongside the B100
entry point so the experiment can reproduce the routing, data loading
and calibration reviewed on Polaris. The older experiment remains a
separate run.

Use Linux and the six Python packages listed in
`requirements_polaris.txt`, with compatible PyTorch and torchvision
versions. The real-weight mapping test requires the checksum-verified
baseline checkpoint. The dry run also requires prepared ImageNet.
The historical B checkpoint is needed only for the optional diagnostic.
These inputs stay outside the repository.

Use the existing `partitionblock` Conda environment. Record Python, PyTorch,
torchvision, NumPy, datasets and PyArrow versions when freezing the reviewed
source. From the directory containing this README:

```bash
PY=/home/hlpootheri/.conda/envs/partitionblock/bin/python
sha256sum -c source/SHA256SUMS
(cd source && OMP_NUM_THREADS=1 "$PY" -B -m unittest -v test_architecture_b test_calibrated_evaluation test_numerical_safety)
"$PY" -B source/train_pretrained.py --dry-run --run "$PWD/runs/b100_layernorm_seed42"
```

Both fusion modes can be verified this way. Dry-run checks the dataset manifest
and shard counts, teacher hash and transfer, exact model parameter count and LR
endpoints. It creates no experiment output. The checkpoint diagnostic has a
bounded CPU mode and optional full-validation and probe flags. Full mode and
`--fit-probe` are intended for a separately authorized compute session.

### Submission commands for later explicit authorization

Use the reviewed and hash-frozen source, verify the queue is clear and confirm
the memory request with Polaris policy. The prior screen requested 4 GB but
Slurm reported peak host RSS above 4 GB with the site's CPU-only selection
accounting. Confirm real memory enforcement before production.

```bash
mkdir -p logs
sbatch --output=logs/slurm-%j.out --error=logs/slurm-%j.err source/train_b100.sbatch fresh --approved-training
# After a completed checkpoint, and with separate authorization:
sbatch --output=logs/slurm-%j.out --error=logs/slurm-%j.err source/train_b100.sbatch resume --approved-training
```

Inspect `runs/b100_layernorm_seed42/{config,initialization,latest,metrics}.json`,
`checkpoints/epoch_*.pth`, `inference/best_raw.json`,
`inference/best_ema.json`, and the allocation logs. The resume configuration
must match the fresh run. A walltime warning is forwarded to the trainer,
which lets a started epoch finish if time permits and stops before starting
another when the measured duration plus margin exceeds remaining time.
Historical B averaged 31.85 min per epoch, about 53 GPU-hours for 100 epochs
at that pace. Revised-model timing is unmeasured.

## Mentor checklist

- [ ] Verify Architecture B shapes, protected routing, and fusion placement.
- [ ] Review the teacher checksum, exact transfer map, and fresh layer initialization.
- [ ] Decide whether independent LayerNorm is the right first intervention and
      whether a short matched control comparison should precede the long run.
- [ ] Approve the separate LR groups, 100-epoch schedule, precision, clipping,
      and unchanged loss. No auxiliary or teacher loss is enabled.
- [ ] Review train-only BN calibration, resume checks, output isolation and storage.
- [ ] Confirm a future bounded GPU smoke test for finite updates, full validation,
      and a save/restart before relying on repeated 24-hour allocations.
- [ ] Verify what source and lightweight tests belong in a future repository.

**Mentor summary.** The historical pretrained B model adapted to 66.868% EMA
top-1 by epoch 5, while replacing its protected embedding changed that score
by 0.002 points. The review candidate normalizes each branch at fusion to test
the measured scale imbalance without changing the protected CNN or routing.
The original fusion is available as a control, and the revised 100-epoch
model has no measured training accuracy yet.

## Review files

- [Historical diagnostic](DIAGNOSTIC_REPORT.md)
- [Source changes](CHANGE_SUMMARY.md)
- [Proposed configuration](proposed_config.json)
- [Verification results](VERIFICATION.md)
- [Proposed Slurm launcher](source/train_b100.sbatch)
