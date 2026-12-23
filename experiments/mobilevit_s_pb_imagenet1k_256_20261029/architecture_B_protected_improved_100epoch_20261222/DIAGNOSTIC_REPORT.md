# Why historical Architecture B underused its protected embedding

Polaris job 26200 completed the five-architecture screen. For B, direct
baseline backbone transfer and conventional new-layer initialization yielded
the following full ImageNet validation results.

| Epoch | Raw top-1 | EMA top-1 |
|---|---:|---:|
| 1 | 59.390% | 23.834% |
| 2 | 63.320% | 58.888% |
| 3 | 64.864% | 64.292% |
| 4 | 65.578% | 66.026% |
| 5 | 66.068% | 66.868% |

The mean EMA top-1 over epochs 3–5 was 65.729%. Full epoch-5 validation
with protected embeddings replaced by a training-derived constant was
66.062% raw (−0.006 percentage points) and 66.866% EMA (−0.002 points).
Historical epoch-5 training traces reported protected/ordinary RMS of
0.0253/0.3401 and gradient norms of 0.01998/1.10321.

## Read-only CPU follow-up

The diagnostic verified the historical resume checkpoint and reloaded the
separately calibrated epoch-5 raw and EMA inference exports by checksum.
Reference means use 160 training images, four initial rows per train shard.
The validation sample includes 128 images from 121 classes, taking 64 initial
rows from each validation shard in the original order. Shuffling uses one
deterministically deranged permutation of the protected embeddings, with
ordinary embeddings, validation order and labels held fixed. Cross-entropy
uses label smoothing 0.1. Data never entered the optimizer.

| Measurement | Raw protected | Raw ordinary | EMA protected | EMA ordinary |
|---|---:|---:|---:|---:|
| Embedding RMS | .024989 | .335366 | .024928 | .404878 |
| Activation p01 / median / p99 | −.056 / .004 / .053 | −.792 / −.001 / .782 | −.072 / −.001 / .073 | −.951 / −.002 / .946 |
| Per-image L2 norm p05 / median / p95 | .387 / .399 / .412 | 4.434 / 5.293 / 6.438 | .342 / .400 / .438 | 5.381 / 6.312 / 7.810 |
| Mean component variance across images | .000020 | .110626 | .000015 | .161682 |
| Mean absolute off-diagonal component correlation | .368 | .108 | .332 | .111 |
| First fusion linear weight block Frobenius norm | 12.948 | 31.346 | 10.051 | 27.393 |
| Branch contribution to first fusion preactivation, RMS | .032248 | .768669 | .024939 | .838459 |
| Mean per-image loss gradient norm at fusion input | .286 | 1.253 | .172 | .894 |

All four embeddings had zero components with variance below 1e-10. The
protected vector varied across images, but its components had much smaller
variance and greater correlation than the ordinary vector. The first MLP
layer's protected weight block was also smaller, leaving protected
preactivations about 24× smaller for raw and 34× smaller for EMA. The input
gradients above measure sensitivity at fusion and have a different
definition than the historical encoder parameter-gradient statistics.

| Condition | Raw top-1 | Raw cross-entropy | Raw prediction changes | EMA top-1 | EMA cross-entropy | EMA prediction changes |
|---|---:|---:|---:|---:|---:|---:|
| Full | 61.719% | 2.387891 | 0 | 61.719% | 2.402090 | 0 |
| Protected replaced by training mean | 61.719% | 2.388199 | 0 | 61.719% | 2.402180 | 0 |
| Protected shuffled | 61.719% | 2.387960 | 0 | 61.719% | 2.402151 | 0 |
| Ordinary replaced by training mean | 0% | 6.964481 | 128 | 0% | 6.951995 | 128 |

The ordinary intervention is a sensitivity check, not an estimate of the
protected branch's standalone accuracy. Constant replacement can also move
inputs off the training distribution. The independent shuffle retains the
sample's protected-vector distribution and agrees with the replacement test.
The protected shuffle changed logits by RMS .008641 raw and .004674 EMA,
compared with 2.331075 and 2.089279 for ordinary mean replacement.
The sample is small and its first-row selection is nonrandom, so use the
historical 50,000-image comparison for the full-validation statement. Exact
activation quantiles, logit deltas and the raw results are in Polaris
`reports/historical_B_cpu_sample.json`.

## What the measurements support

The strongest evidence is for scale imbalance at fusion and ordinary-branch
dominance. The protected branch has measurable image-dependent variation,
but this experiment cannot tell whether it encodes class information that a
different classifier could exploit. The protected CNN and ordinary
projection shared the new-layer LR of about 9.99e-4 at epoch 5. The backbone
used about 2.00e-4 and every optimizer update that epoch hit global clipping.
This leaves optimizer effects possible, without isolating a protected LR or
initialization effect.

Branch-specific LayerNorm directly tests the measured scale imbalance. The
original fusion remains the control. Changing the protected LR, adding a
gate, modifying the fusion objective or fitting a protected initializer
would add independent variables. Retain conventional initialization until
a train-only experiment shows evidence for a better one. See the README for
exact tensor mapping and why the teacher's convolution tensors do not
directly map to the protected encoder.

## Optional next diagnostic

`source/diagnose_screen_b.py --full-validation --fit-probe --train-per-shard 410`
adds a frozen-feature ridge probe for each branch of raw and EMA, fitted
using standardized training embeddings and training labels only. All four
are scored on the same ordered validation set. The command also evaluates
the shuffle and ordinary-mean ablations across all 50,000 images. Supply the
screen and a fresh output path as required arguments. The budget is about
132,800 backbone forwards (16,400 train plus 50,000 validation, twice),
plus small CPU linear solves. Allow an estimated 15–30 GPU minutes including
dataset I/O, pending timing. The full follow-up and probe were not launched.
