#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --time=01:00:00
#SBATCH --job-name=pb-mvit-s-bench
set -euo pipefail
python benchmark_gpu.py --dataset-root "${DATASET_ROOT:-/scratch/hlpootheri/imagenet-1k-256x256-1bd0400}" --batch-size "${BATCH_SIZE:?set BATCH_SIZE}" --accumulation-steps "${ACCUMULATION_STEPS:?set ACCUMULATION_STEPS}"
