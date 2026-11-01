#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --time=00:30:00
#SBATCH --job-name=pb-mvit-s-smoke
set -euo pipefail
python - <<'PY'
import torch
from mobilevit_pb import PartitionBlockMobileViTSmall
m=PartitionBlockMobileViTSmall().cuda(); x=torch.randn(int(__import__('os').environ.get('BATCH_SIZE','1')),3,256,256,device='cuda',requires_grad=True)
with torch.autocast('cuda',dtype=torch.bfloat16): y=m(x); y.square().mean().backward()
print({'shape':tuple(y.shape),'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()})
PY
