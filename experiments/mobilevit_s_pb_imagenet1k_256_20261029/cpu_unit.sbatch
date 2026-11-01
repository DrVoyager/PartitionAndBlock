#!/bin/bash
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=pb-mvit-s-tests
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate partitionblock
python -m unittest -v test_experiment.py test_polaris_resume.py
python -m py_compile mobilevit_pb.py train_imagenet1k.py benchmark_gpu.py
