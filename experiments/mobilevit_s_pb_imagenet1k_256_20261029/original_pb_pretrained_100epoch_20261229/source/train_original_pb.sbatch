#!/bin/bash
#SBATCH --job-name=pb-mvit-orig100
#SBATCH --partition=gpu
#SBATCH --account=basic
#SBATCH --qos=basic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
set -euo pipefail
[[ "$#" -eq 2 && "$2" == "--approved-training" ]] || { echo 'Usage: fresh|resume --approved-training' >&2; exit 2; }
mode="$1"
case "$mode" in
  fresh) options=();;
  resume) options=(--resume);;
  *) exit 2;;
esac
[[ "${SLURM_CLUSTER_NAME:-}" == cpp-hpc ]] || {
  echo 'This launcher is intended for the Polaris deployment' >&2
  exit 2
}
cd "$SLURM_SUBMIT_DIR"
sha256sum --quiet -c SOURCE_MANIFEST.sha256
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
unset DATASET_ROOT
python=/home/hlpootheri/.conda/envs/partitionblock/bin/python
child=''
forward() { if [[ -n "$child" ]]; then kill -s "$1" "$child" 2>/dev/null || true; fi; }
trap 'forward USR1' USR1
trap 'forward TERM' TERM
if [[ "$mode" == fresh ]]; then
  "$python" -B source/gpu_preflight.py
fi
"$python" -B source/train_pretrained.py --enable-training \
  --run "$PWD/runs/original_pb_seed42" "${options[@]}" &
child=$!
while true; do
  status=0
  wait "$child" || status=$?
  if [[ "$status" -le 128 ]] || ! kill -0 "$child" 2>/dev/null; then break; fi
done
exit "$status"
