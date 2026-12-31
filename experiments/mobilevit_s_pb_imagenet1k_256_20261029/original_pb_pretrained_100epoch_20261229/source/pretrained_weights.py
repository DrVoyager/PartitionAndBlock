"""Direct baseline EMA backbone transfer."""
from pathlib import Path, PurePosixPath

import numpy as np

import torch

from calibrated_evaluation import file_sha256

TEACHER_PATH = '/home/hlpootheri/mobilevit_s_imagenet1k_256_20261025/full_300epoch/checkpoints/mobilevit_s_imagenet1k_best_ema.pth'
TEACHER = Path(TEACHER_PATH)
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
    # The trusted training snapshot includes NumPy RNG metadata and a Linux path.
    from numpy._core.multiarray import _reconstruct, scalar

    allowed = [np.ndarray, np.dtype, (PurePosixPath, 'pathlib.PosixPath'),
               (_reconstruct, 'numpy._core.multiarray._reconstruct'),
               (scalar, 'numpy._core.multiarray.scalar')]
    allowed.extend(type(np.dtype(t)) for t in (np.uint32, np.float64, np.float32, np.int64))
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (checkpoint['epoch'], checkpoint['num_classes'], checkpoint['image_size'],
            checkpoint['variant'], checkpoint['dataset_revision'], checkpoint['dataset_id'],
            checkpoint['best_ema_top1']) != (
            169, 1000, 256, 'small', '1bd0400450249a7fe90c0aece37d0d03e7ea956a',
            'benjamin-paine/imagenet-1k-256x256', 75.53):
        raise ValueError('Unexpected teacher checkpoint metadata')
    return checkpoint['ema_state_dict']


def initialize(model, teacher):
    destination = model.state_dict()
    classifier = {'classifier.3.weight', 'classifier.3.bias'}
    for key, shape in (('classifier.3.weight', (1000, 640)), ('classifier.3.bias', (1000,))):
        if key not in teacher or tuple(teacher[key].shape) != shape:
            raise ValueError(f'Unexpected baseline classifier tensor {key}')
    mapped = {}
    key_map = {}
    for key, value in teacher.items():
        if key in classifier:
            continue
        target = backbone_key(key)
        if target not in destination:
            raise ValueError(f'No backbone destination for {key} -> {target}')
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
    parameter_tensors = sum(k in parameters for k in mapped)
    if parameter_tensors != 213:
        raise ValueError('Unexpected backbone parameter/buffer split')
    model.load_state_dict(destination, strict=True)
    return dict(method='direct', teacher_sha256=TEACHER_SHA, teacher_epoch=169,
                teacher_field='ema_state_dict', state_tensors=len(mapped),
                parameter_tensors=parameter_tensors, buffers=len(mapped)-parameter_tensors,
                trainable_parameters=count, mapping=key_map, excluded=sorted(classifier),
                incompatible=[], newly_initialized=sorted(set(destination)-set(mapped)))
