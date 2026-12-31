# Historical original P&B source audit

The matching run was `/home/hlpootheri/mobilevit_s_pb_imagenet1k_256_20261029/gated_batch32_20261218`. Slurm job 24660 finished with exit `0:0` in 04:43:30. The frozen `source/` there was inspected through the authenticated Polaris shell. The corresponding local implementation is the parent directory of this experiment. An additional local copy lives in `../pretrained_pb_20261221/reference/`.

| Frozen file | SHA-256 |
|---|---|
| mobilevit_pb.py | `7141de1b02d6f5bb5d877fb61fe10d1ff5b7a37dc06219a0fce10d8548b86232` |
| train_imagenet1k.py | `204f17a64ae0fdf143cdad96ab7b23bb1c8d2cefda3567cf7cc9f362a40fc5f4` |
| pilot_gate.py | `d7fef4f58d689125537b6e0b8a175e39057b054bbc3bd7fcf4e007e2c601f5d8` |

`checkpoints/run_config.json` records `mobilevit_s_pb`, `stem`, `[16,128,128]`, mask side 42, learned fill, width 1.0, pool size 2 and branch embeddings of 256. The saved `checkpoints/mobilevit_s_imagenet1k_last.pth` reported epoch 93 and update 116,343. Its raw state loaded strictly into the frozen model. The tensor at `mask_fill` had 16 nonzero elements at epoch 93. The checkpoint's SHA-256 was `377a5d533533176b3b79ac99e891b550d535043442df1fc0952b256b0cf2d6b4`. The final metric row reports raw 30.230% and EMA 29.950% top-1. The historical config's `apple_cvnets_commit` field shows the P&B repository hash. The frozen model constants at lines 6?7 identify the P&B and Apple commits separately.

## Exact model

| Component | Verified behavior | Historical source |
|---|---|---|
| Stem and split | RGB 256?256 through bias-free 3?16 convolution, 3?3, stride 2, padding 1, BatchNorm2d, SiLU. Split immediately after activation at 16?128?128. | `mobilevit_pb.py:11?14,58?65,95?98` |
| Routing | Protected crop `[:, :, 43:85, 43:85]`. Ordinary path retains the rest of the stem map and broadcasts a learned `1?16?1?1` image-independent fill within the crop. Fill initializes to zero and is trainable. | `mobilevit_pb.py:90?119` |
| Protected encoder | Four bias-free 3?3 padded convolutions, channels 16?32?64?128?128, strides 1, 2, 2, 1, padding 1 for all. Eight-group GroupNorm and GELU after each. Adaptive average pool 2?2, flatten and affine 512?256. | `mobilevit_pb.py:16?26,75?83` |
| Ordinary encoder | Layers 1?5 and expansion of MobileViT-v1 Small. Stage channels 32, 64, 96, 128, 160. Inverted residual expansion 4. Transformer widths 144, 192, 240, FFN widths 288, 384, 480, depths 2, 4, 3, four heads and 2?2 patches. Expansion 640, global average pool and affine 640?256. | `mobilevit_pb.py:28?73,97?99,113?119` |
| Fusion | Concatenate protected then ordinary to 512 dimensions. Linear 512?512, ReLU, dropout .3, Linear 512?256, ReLU, Linear 256?1000. No affine LayerNorm in fusion. Transformer LayerNorm remains. | `mobilevit_pb.py:85?88,115?119` |
| Parameters | 6,128,984 total and trainable. Stem 464, server 4,937,168, protected 376,256, ordinary projection 164,096, fusion 650,984, fill 16. | Strict checkpoint reconstruction, `mobilevit_pb.py:122`, `../PARAMETER_COUNT.md` |

## What the historical gate did

The configuration explicitly enabled `--pilot-gate` with `batch32_pilot_v1`. Frozen `train_imagenet1k.py:491?500,582?645` prepares fixed full-validation references, saves correctness records, applies the policy following completed validation, and saves the resulting phase with training state. `pilot_gate.py:110?149` tests paired accuracy gains and stability over epochs 85?86 and then stops on insufficient best-EMA improvement. Job 24660's stdout records pilot acceptance at epoch 86 and stagnation at 93. There are no trainable gates, branch weights or conditional routing decisions associated with that policy in the strict-loaded model. This is a historical training decision and differs from the user-requested 100-epoch methodology.

Job 24660 continued the scratch-trained epoch-84 checkpoint, preserving optimizer, RNG and schedule position. It migrated physical batch and accumulation from 2?512 to 32?32, used four workers, FP32, clip 1.0, EMA .9995 and multiplied its 200-epoch schedule by .1. These historical controls are separated from the fixed model definition in this experiment.
