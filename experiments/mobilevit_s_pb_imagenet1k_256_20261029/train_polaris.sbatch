#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --job-name=pb-mvit-s-imagenet
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "$PWD/polaris_resume.sh"
resolve_resume_flag
CHECKPOINT_DIR="$PWD/full_100epoch/checkpoints"
METRICS_FILE="$PWD/full_100epoch/logs/metrics.jsonl"
mkdir -p "$CHECKPOINT_DIR" "$(dirname "$METRICS_FILE")"
python train_imagenet1k.py --dataset-root "${DATASET_ROOT:-/scratch/hlpootheri/imagenet-1k-256x256-1bd0400}" --epochs "${EPOCHS:-100}" --batch-size "${BATCH_SIZE:-2}" --accumulation-steps "${ACCUMULATION_STEPS:-512}" --effective-batch-size "${EFFECTIVE_BATCH_SIZE:-1024}" --checkpoint-dir "$CHECKPOINT_DIR" --metrics-file "$METRICS_FILE" "${RESUME_FLAG[@]}"
