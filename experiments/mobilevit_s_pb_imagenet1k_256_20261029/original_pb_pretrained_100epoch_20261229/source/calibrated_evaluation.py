"""Train-only BatchNorm calibration, immutable inference exports, and provenance."""
import hashlib
import json
import os
import random
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from numerical_safety import require_finite

POLICY_VERSION = 'train_bn_v1'


def evaluation_policy(args):
    return dict(version=POLICY_VERSION, calibration_split='train',
                calibration_images=args.calibration_images,
                calibration_batch_size=args.calibration_batch_size,
                calibration_workers=args.calibration_workers,
                sample_seed=733, augmentation_seed=731,
                transform='RandomResizedCrop256_RandomHorizontalFlip_ImageNetNormalize',
                momentum='cumulative', dropout=False,
                validation_batch_size=args.evaluation_batch_size)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tensor_digest(items):
    digest = hashlib.sha256()
    for name, tensor in items:
        value = tensor.detach().cpu().contiguous()
        digest.update(str((name, str(value.dtype), list(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def isolated_rng(seed=731):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state); np.random.set_state(numpy_state)


def calibration_factory(train_dataset, policy, worker_init_fn):
    if not 1 <= policy['calibration_images'] <= len(train_dataset):
        raise ValueError('Calibration sample count exceeds training dataset')
    indices = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(
        policy['sample_seed']))[:policy['calibration_images']].tolist()
    index_sha = hashlib.sha256(json.dumps(indices, separators=(',', ':')).encode()).hexdigest()

    def make_loader():
        return DataLoader(Subset(train_dataset, indices),
                          batch_size=policy['calibration_batch_size'], shuffle=False,
                          num_workers=policy['calibration_workers'],
                          generator=torch.Generator().manual_seed(policy['augmentation_seed']),
                          worker_init_fn=worker_init_fn, pin_memory=torch.cuda.is_available())
    return make_loader, index_sha


@torch.inference_mode()
def recalibrate_batchnorm(model, batches, device):
    model.eval()
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not norms or any(not m.track_running_stats for m in norms):
        raise ValueError('Calibration requires BatchNorm with running statistics')
    momenta = [m.momentum for m in norms]
    seen = 0
    try:
        for module in norms:
            module.reset_running_stats(); module.momentum = None; module.train()
        for images, _ in batches:
            images = images.to(device, non_blocking=True)
            require_finite(images, 'calibration training images')
            require_finite(model(images), 'calibration logits')
            seen += images.size(0)
        if not seen:
            raise ValueError('Empty calibration loader')
        require_finite(model.state_dict(), 'calibrated model')
        for module in norms:
            if (module.running_var < 0).any().item():
                raise FloatingPointError('Negative calibrated BatchNorm variance')
        return seen
    finally:
        for module, momentum in zip(norms, momenta):
            module.momentum = momentum
        model.eval()


def atomic_json(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_inference(path, expected_sha256=None):
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise ValueError('Inference checkpoint file checksum mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload.get('checkpoint_kind') != 'calibrated_inference':
        raise ValueError('Expected an inference-only checkpoint')
    require_finite(payload['model_state_dict'], 'inference checkpoint')
    if tensor_digest(payload['model_state_dict'].items()) != payload['model_state_sha256']:
        raise ValueError('Inference tensor checksum mismatch')
    for name, value in payload['model_state_dict'].items():
        if name.endswith('running_var') and (value < 0).any().item():
            raise FloatingPointError('Negative inference BatchNorm variance')
    return payload


def export_and_evaluate(source, make_calibration, validation, evaluate_fn,
                        directory, identity, policy, device):
    """Evaluate the reloaded artifact; source state and caller RNG stay intact."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    original_digest = tensor_digest(source.state_dict().items())
    with isolated_rng(policy['augmentation_seed']):
        candidate = deepcopy(source).to(device).eval()
        candidate.requires_grad_(False)
        weights = tensor_digest(candidate.named_parameters())
        seen = recalibrate_batchnorm(candidate, make_calibration(), device)
        if seen != policy['calibration_images']:
            raise ValueError('Unexpected calibration image count')
        if tensor_digest(candidate.named_parameters()) != weights:
            raise AssertionError('Calibration changed learned parameters')
        state = {k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()}
        state_digest = tensor_digest(state.items())
        identity_hash = hashlib.sha256(json.dumps(
            dict(identity=identity, policy=policy), sort_keys=True).encode()).hexdigest()[:12]
        path = directory / f"epoch_{identity['epoch']:03d}_{identity['weights']}_{identity_hash}_{state_digest[:12]}.pth"
        payload = dict(checkpoint_kind='calibrated_inference', schema_version=1,
                       identity=identity, evaluation_policy=policy,
                       model_state_sha256=state_digest, model_state_dict=state)
        if path.exists():
            saved = load_inference(path)
            if saved['identity'] != identity or saved['evaluation_policy'] != policy:
                raise ValueError('Existing inference artifact provenance mismatch')
        else:
            temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
            try:
                torch.save(payload, temporary)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        sha = file_sha256(path)
        reloaded = load_inference(path, sha)
        candidate.load_state_dict(reloaded['model_state_dict'])
        metrics = evaluate_fn(candidate, validation)
        require_finite(metrics, 'calibrated validation metrics')
        if tensor_digest(candidate.state_dict().items()) != state_digest:
            raise AssertionError('Validation modified the inference model')
        if file_sha256(path) != sha:
            raise AssertionError('Inference file changed during evaluation')
    if tensor_digest(source.state_dict().items()) != original_digest:
        raise AssertionError('Calibration or validation modified training source')
    record = dict(identity=identity, evaluation_policy=policy, metrics=metrics,
                  artifact=str(path.resolve()), artifact_sha256=sha,
                  model_state_sha256=state_digest)
    atomic_json(record, path.with_suffix('.json'))
    return record


def load_best(directory, weights, policy):
    path = Path(directory) / f'best_{weights}.json'
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record['evaluation_policy'] != policy or record['identity']['weights'] != weights:
        raise ValueError('Best inference checkpoint evaluation policy mismatch')
    payload = load_inference(record['artifact'], record['artifact_sha256'])
    if payload['identity'] != record['identity'] or payload['evaluation_policy'] != policy:
        raise ValueError('Best manifest does not match inference provenance')
    require_finite(record['metrics'], 'best inference metrics')
    return record


def publish_best(directory, record):
    weights = record['identity']['weights']
    payload = load_inference(record['artifact'], record['artifact_sha256'])
    if payload['identity'] != record['identity'] or payload['evaluation_policy'] != record['evaluation_policy']:
        raise ValueError('Cannot publish a best manifest with mismatched provenance')
    require_finite(record['metrics'], 'published best metrics')
    current = load_best(directory, weights, record['evaluation_policy'])
    if current is None or record['metrics']['top1'] > current['metrics']['top1']:
        atomic_json(record, Path(directory) / f'best_{weights}.json')
        return record
    return current
