# Baseline EMA initialization

The source is the epoch-169 EMA state of the custom 5,578,632-parameter MobileViT-v1 Small baseline. Dataset revision `1bd0400450249a7fe90c0aece37d0d03e7ea956a`, 256?256, 1,000 classes, reported EMA top-1 75.530%.

```text
/home/hlpootheri/mobilevit_s_imagenet1k_256_20261025/full_300epoch/checkpoints/mobilevit_s_imagenet1k_best_ema.pth
SHA-256 f3104b4b69bc62a4f698b7eddbde50d5ed72360e97b76b3bf152f4853fa6e6e6
```

The hash is checked before load. The baseline snapshot includes NumPy RNG metadata and a Linux path. The loader uses a scoped weights-only allowlist for those specific types and checks epoch, accuracy, variant, resolution, classes and dataset identity. A prior verified local staging copy of the same file passed this loader on Windows. The new Polaris trainer's preflight against its configured path remains pending.

| Mapping | Result from the actual baseline EMA tensors |
|---|---|
| Stem | `stem.* ? client.*` |
| Stage 1?5 and expansion | `layer_1?layer_5, expansion ? server_backbone.0?5` |
| Renamed inner modules | `local_rep ? local`, `norm1 ? n1`, `norm2 ? n2`, `ffn.3 ? ffn.2` |
| Full backbone | 309 state tensors, 213 parameter tensors, 96 buffers, 4,937,632 trainable parameters |
| Excluded | `classifier.3.weight` and `classifier.3.bias` |
| Incompatible | Zero in the verified mapping. Missing, unknown, duplicate, nonfinite, wrong-size or wrong-dtype backbone tensors raise an error. |
| Fresh | 1,191,352 trainable P&B parameters. Historical initialization for protected encoder, projections, fusion and learned fill. All fresh tensors remained bitwise equal through transfer. |

[TRANSFER_MAPPING.json](TRANSFER_MAPPING.json) records each transferred, excluded and newly initialized tensor. The new `initialization.json` will be regenerated on a fresh launch. EMA starts as an exact copy of the initialized model. AdamW moments start empty and the first update uses the initial warmup LRs. A same-run resume restores these states from its own completed epoch.
