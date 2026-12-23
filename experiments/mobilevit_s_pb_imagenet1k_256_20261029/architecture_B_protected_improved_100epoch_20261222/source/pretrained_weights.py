"""Exact backbone transfer and optional checkpoint-only classifier-subspace initialization."""
from pathlib import Path

import torch

from calibrated_evaluation import file_sha256

TEACHER = Path('/home/hlpootheri/mobilevit_s_imagenet1k_256_20261025/full_300epoch/checkpoints/mobilevit_s_imagenet1k_best_ema.pth')
TEACHER_SHA = 'f3104b4b69bc62a4f698b7eddbde50d5ed72360e97b76b3bf152f4853fa6e6e6'
STAGES = ('stem', 'layer_1', 'layer_2', 'layer_3', 'layer_4', 'layer_5', 'expansion')


def backbone_key(key):
    stage, suffix = key.split('.', 1)
    if stage not in STAGES:
        raise ValueError(f'Unexpected baseline stage {stage}')
    prefix = 'client' if stage == 'stem' else f'server_backbone.{STAGES.index(stage)-1}'
    for old, new in (('.local_rep.', '.local.'), ('.norm1.', '.n1.'), ('.norm2.', '.n2.'), ('.ffn.3.', '.ffn.2.')):
        suffix = suffix.replace(old, new)
    return prefix + '.' + suffix


def read_teacher(path=TEACHER):
    if file_sha256(path) != TEACHER_SHA:
        raise ValueError('Teacher checksum mismatch')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['epoch'] != 169 or checkpoint['num_classes'] != 1000 or checkpoint['image_size'] != 256:
        raise ValueError('Unexpected teacher checkpoint metadata')
    return checkpoint['ema_state_dict']


def initialize(model, teacher, method):
    destination = model.state_dict()
    classifier = {'classifier.3.weight', 'classifier.3.bias'}
    mapped = {}
    key_map = {}
    for key, value in teacher.items():
        if key in classifier:
            continue
        target = backbone_key(key)
        expected = destination[target]
        if target in mapped or expected.shape != value.shape or expected.dtype != value.dtype:
            raise ValueError(f'Incompatible tensor {key} -> {target}')
        if not torch.isfinite(value).all():
            raise ValueError(f'Nonfinite teacher tensor {key}')
        mapped[target] = value
        key_map[key] = target
    expected_keys = {k for k in destination if k.startswith(('client.', 'server_backbone.'))}
    parameters = dict(model.named_parameters())
    count = sum(parameters[k].numel() for k in mapped if k in parameters)
    if set(mapped) != expected_keys or len(mapped) != 309 or count != 4937632:
        raise ValueError('Incomplete baseline backbone transfer')
    destination.update(mapped)
    tailoring = None
    if method == 'svd_projection':
        weight = teacher['classifier.3.weight']
        bias = teacher['classifier.3.bias']
        if tuple(weight.shape) != (1000, 640) or tuple(bias.shape) != (1000,) or not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError('Unexpected baseline classifier')
        _, singular, right = torch.linalg.svd(weight.double(), full_matrices=False)
        basis = right[:256]
        signs = basis.gather(1, basis.abs().argmax(1, keepdim=True)).sign()
        basis = basis * signs
        original = destination['ordinary.2.weight']
        original_cpu = original.detach().to(device=basis.device, dtype=basis.dtype)
        scale = original_cpu.norm() / basis.norm()
        destination['ordinary.2.weight'] = (basis * scale).to(original)
        tailoring = dict(source='classifier.3.weight', destination='ordinary.2.weight', rank=256,
                         projection_frobenius_norm=float(original.norm()),
                         retained_classifier_squared_energy=float(singular[:256].square().sum() / singular.square().sum()))
    elif method != 'direct':
        raise ValueError(f'Unknown initialization {method}')
    model.load_state_dict(destination, strict=True)
    return dict(method=method, teacher_sha256=TEACHER_SHA, teacher_epoch=169, teacher_field='ema_state_dict',
                state_tensors=len(mapped), parameter_tensors=sum(k in parameters for k in mapped),
                trainable_parameters=count, mapping=key_map, tailoring=tailoring)
