"""Bounded CUDA check in its own process within the authorized fresh job."""
import json
import os
import resource
from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from calibrated_evaluation import recalibrate_batchnorm
from numerical_safety import require_finite
from pretrained_weights import initialize, read_teacher
from train_pretrained import initial_checks, make_model, make_optimizer, training_device
from training_support import topk_correct


def main():
    if os.environ.get('SLURM_CLUSTER_NAME') != 'cpp-hpc' or not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU preflight requires the authorized Polaris allocation')
    device = training_device()
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one allocated CUDA device')
    model = make_model(42).to(device)
    report = initialize(model, read_teacher())
    optimizer = make_optimizer(model)
    params = [p for group in optimizer.param_groups for p in group['params']]
    if len(params) != len({id(p) for p in params}) or {id(p) for p in params} != {id(p) for p in model.parameters()}:
        raise ValueError('Incomplete or duplicate optimizer coverage')
    ema = deepcopy(model).eval().requires_grad_(False)
    fixture = DataLoader(TensorDataset(torch.rand(4, 3, 256, 256, generator=torch.Generator().manual_seed(42)),
                                       torch.arange(4)), batch_size=2)
    criterion = nn.CrossEntropyLoss(label_smoothing=.1)
    branches = initial_checks(model, fixture, criterion, device)
    for candidate in (model, ema):
        if recalibrate_batchnorm(candidate, fixture, device) != 4:
            raise ValueError('Incomplete fixture calibration')
        with torch.inference_mode():
            x, y = next(iter(fixture))
            logits = candidate(x.to(device))
            require_finite((logits, criterion(logits, y.to(device))), 'fixture validation')
            topk_correct(logits, y.to(device))
    if optimizer.state:
        raise AssertionError('Unexpected preflight optimizer update')
    print(json.dumps(dict(event='gpu_preflight_pass', gpu=torch.cuda.get_device_name(),
                          parameters=sum(p.numel() for p in params), mapped=report['state_tensors'],
                          parameter_tensors=report['parameter_tensors'], buffers=report['buffers'],
                          host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                          gpu_peak_bytes=torch.cuda.max_memory_allocated(), **branches),
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
