# Polaris runbook

Run from this directory. Do not submit automatically. First run unit tests and compilation, then submit only after explicit authorization:

```bash
python -m unittest -v test_experiment.py test_polaris_resume.py
python -m py_compile mobilevit_pb.py train_imagenet1k.py
BATCH_SIZE=1 ACCUMULATION_STEPS=32 sbatch smoke_gpu.sbatch
DATASET_ROOT=${DATASET_ROOT:-/scratch/hlpootheri/imagenet-1k-256x256-1bd0400} BATCH_SIZE="${BATCH_SIZE:?set BATCH_SIZE}" ACCUMULATION_STEPS="${ACCUMULATION_STEPS:?set ACCUMULATION_STEPS}" sbatch benchmark_gpu.sbatch
DATASET_ROOT=${DATASET_ROOT:-/scratch/hlpootheri/imagenet-1k-256x256-1bd0400} EPOCHS=100 BATCH_SIZE=2 ACCUMULATION_STEPS=512 EFFECTIVE_BATCH_SIZE=1024 sbatch train_polaris.sbatch
```

The smoke and benchmark scripts are synthetic and real-data checks respectively. Set `BATCH_SIZE` and `ACCUMULATION_STEPS` to the physical batch and accumulation configuration being evaluated; the benchmark calculates and reports their product as effective batch size. Inspect peak memory and images/sec before selecting production batch size. Checkpoints are isolated under this experiment. The trainer rejects baseline checkpoints and incompatible P&B identity fields.
