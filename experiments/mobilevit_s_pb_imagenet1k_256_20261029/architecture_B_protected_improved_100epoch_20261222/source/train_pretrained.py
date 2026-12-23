"""Prepare or run a fresh 100-epoch pretrained Architecture B experiment."""
import argparse
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

import train_imagenet1k as shared
from calibrated_evaluation import (atomic_json, calibration_factory, evaluation_policy,
                                   export_and_evaluate, file_sha256, isolated_rng,
                                   load_inference, publish_best)
from architecture_b import FUSION_MODES, PARAMETERS, make_architecture_b
from mobilevit_pb import ProtectedEncoder
from numerical_safety import require_finite, safe_optimizer_step
from pretrained_weights import TEACHER, TEACHER_SHA, initialize, read_teacher

EPOCHS, BATCH, ACCUM, UPDATES = 100, 32, 32, 1251
PEAKS = {'backbone': 2e-4, 'new': 1e-3}
EMA = .9995
DEFAULT_FUSION = 'layernorm'


def schedule(update, peak):
    if not 1 <= update <= EPOCHS * UPDATES:
        raise ValueError(f'Update outside schedule: {update}')
    if update <= UPDATES:
        return peak * (.1 + .9 * (update - 1) / (UPDATES - 1))
    progress = (update - UPDATES) / ((EPOCHS - 1) * UPDATES)
    return peak * (.05 + .95 * .5 * (1 + math.cos(math.pi * progress)))


def make_model(fusion, seed):
    with isolated_rng(seed):
        model = make_architecture_b(fusion)
    # Preserve the historical screen's common protected initialization policy.
    with isolated_rng(seed + 1):
        model.protected = ProtectedEncoder(protected_width=1., pool_size=3)
    nn.init.zeros_(model.protected.projection[1].bias)
    return model


def recipe(args):
    return dict(architecture='B', parameters=PARAMETERS[args.fusion], fusion=args.fusion,
                mask_side=42, protected_width=1.0, protected_pool_size=3, embedding_dim=256,
                initializer='direct', teacher_path=str(TEACHER), teacher_sha256=TEACHER_SHA,
                teacher_epoch=169, teacher_field='ema_state_dict',
                seed=args.seed, dataset=str(args.dataset.resolve()), revision=shared.DATASET_REVISION,
                precision='fp32', batch=BATCH, accumulation=ACCUM, effective_batch=BATCH*ACCUM,
                workers=args.workers, evaluation_policy=evaluation_policy(args),
                max_grad_norm=1., ema=EMA, weight_decay=.01, label_smoothing=.1, optimizer='AdamW',
                horizon=EPOCHS, updates_per_epoch=UPDATES, total_updates=UPDATES*EPOCHS, lr_peaks=PEAKS,
                warmup_updates=UPDATES, lr_start_fraction=.1, lr_end_fraction=.05,
                protected_auxiliary_loss=False, separate_protected_lr=False, freeze_backbone=False,
                teacher_guided_fitting=False)


def validate_resume_config(state, config):
    epoch = state['epoch']
    if (state.get('checkpoint_kind') != 'training_resume' or state.get('config') != config
            or not 1 <= epoch <= EPOCHS or epoch * UPDATES != state['optimizer_update']):
        raise ValueError('Incompatible Architecture B same-run checkpoint')
    expected_schedule = dict(total_updates=EPOCHS * UPDATES, update=epoch * UPDATES, peaks=PEAKS)
    if state['scheduler_state_dict'] != expected_schedule:
        raise ValueError('Incompatible saved schedule position')


def make_optimizer(model):
    groups = {'backbone': [], 'new': []}
    for name, parameter in model.named_parameters():
        group = 'backbone' if name.startswith(('client.', 'server_backbone.')) else 'new'
        groups[group].append(parameter)
    return torch.optim.AdamW(
        [dict(name=name, params=params, lr=schedule(1, PEAKS[name])) for name, params in groups.items()],
        weight_decay=.01)


def epoch_loader(dataset, seed, epoch, workers):
    # Separate deterministic sampler and worker streams. Recreating workers at
    # every epoch makes a restarted epoch independent of prior worker lifetimes.
    key = seed * 100003 + epoch * 2
    return DataLoader(dataset, batch_size=BATCH, drop_last=True, num_workers=workers,
                      sampler=RandomSampler(dataset, generator=torch.Generator().manual_seed(key)),
                      generator=torch.Generator().manual_seed(key + 1), worker_init_fn=shared.seed_worker,
                      pin_memory=True)


def resolve_latest(root):
    candidates = sorted((root / 'checkpoints').glob('epoch_???.pth'))
    return candidates[-1] if candidates else None


def publish(root, path, state):
    for record in state['best'].values():
        publish_best(root / 'inference', record)
    atomic_json(state['history'], root / 'metrics.json')
    atomic_json(dict(path=str(path), sha256=file_sha256(path), epoch=state['epoch'],
                     optimizer_update=state['optimizer_update']), root / 'latest.json')


def evaluate_epoch(model, ema, loaders, root, identity, policy, criterion, device):
    calibration, validation = loaders
    results = {}
    for role, source in [('raw', model), ('ema', ema)]:
        record = export_and_evaluate(
            source, calibration, validation,
            lambda candidate, batches: evaluate_with_contribution(candidate, batches, calibration, criterion, device),
            root / 'inference', dict(identity, weights=role), policy, device)
        results[role] = record
    return results


@torch.inference_mode()
def evaluate_with_contribution(model, validation, calibration, criterion, device):
    # Fit the fixed reference embedding on one training-only batch.
    images, _ = next(iter(calibration()))
    reference = model.protected(model.protected_crop(model.client(images.to(device)))).mean(0, keepdim=True)
    loss_sum = top1 = top5 = replaced_top1 = count = 0
    for images, labels in validation:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        protected, ordinary = model.forward_parts(images)
        logits = model.fusion(protected, ordinary)
        replaced = model.fusion(reference.expand_as(protected), ordinary)
        loss = criterion(logits, labels)
        require_finite((logits, replaced, loss), 'validation')
        n = len(labels)
        c1, c5 = shared.topk_correct(logits, labels)
        top1 += c1
        top5 += c5
        replaced_top1 += shared.topk_correct(replaced, labels)[0]
        loss_sum += loss.item() * n
        count += n
    if count != 50000:
        raise ValueError(f'Incomplete validation: {count}')
    return dict(loss=loss_sum/count, top1=100*top1/count, top5=100*top5/count,
                protected_mean_replaced_top1=100*replaced_top1/count,
                protected_contribution_pp=100*(top1-replaced_top1)/count)


def initial_checks(model, train, criterion, device):
    with isolated_rng(917):
        images, labels = next(iter(train))
        model.eval()
        protected, ordinary = model.forward_parts(images.to(device))
        logits = model.fusion(protected, ordinary)
        loss = criterion(logits, labels.to(device))
        require_finite((protected, ordinary, logits, loss), 'initial outputs')
        loss.backward()
        groups = {}
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                raise ValueError(f'Initial gradient missing for {name}')
            require_finite(parameter.grad, name)
            group = name.split('.')[0]
            groups[group] = groups.get(group, 0.) + parameter.grad.square().sum().item()
        if any(value <= 0 for value in groups.values()):
            raise ValueError(f'Initial gradient missing for a branch: {groups}')
        with torch.no_grad():
            ablated = model.fusion(protected.mean(dim=0, keepdim=True).expand_as(protected), ordinary)
            diagnostics = dict(loss=float(loss), gradient_norms={k: math.sqrt(v) for k, v in groups.items()},
                               protected_rms=float(protected.square().mean().sqrt()),
                               ordinary_rms=float(ordinary.square().mean().sqrt()),
                               protected_mean_replacement_logit_rms=float((ablated - logits).square().mean().sqrt()))
    model.zero_grad(set_to_none=True)
    return diagnostics


def training_epoch(model, ema, optimizer, loader, criterion, device, update, epoch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = protected_sum = ordinary_sum = gradient_sum = max_norm = 0.
    clipped = 0
    branch_norms = {'protected': [], 'ordinary_path': []}
    for index, (images, labels) in enumerate(loader):
        if index == UPDATES * ACCUM:
            break
        try:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            require_finite(images, 'train images')
            protected, ordinary = model.forward_parts(images)
            logits = model.fusion(protected, ordinary)
            loss = criterion(logits, labels)
            require_finite((protected, ordinary, logits, loss), 'train forward')
            (loss / ACCUM).backward()
            loss_sum += loss.item()
            if index % ACCUM == 0:
                protected_sum += protected.detach().square().mean().sqrt().item()
                ordinary_sum += ordinary.detach().square().mean().sqrt().item()
            if (index + 1) % ACCUM:
                continue
            for group in optimizer.param_groups:
                group['lr'] = schedule(update + 1, PEAKS[group['name']])
            if update % 25 == 0:
                for group, prefixes in [('protected', ('protected.',)),
                                        ('ordinary_path', ('server_backbone.', 'ordinary.'))]:
                    gradients = [p.grad.detach().square().sum() for k, p in model.named_parameters()
                                 if k.startswith(prefixes) and p.grad is not None]
                    branch_norms[group].append(torch.stack(gradients).sum().sqrt().item())
            norm = safe_optimizer_step(model, optimizer, 1.)
            shared.update_ema(ema, model, EMA)
            optimizer.zero_grad(set_to_none=True)
            update += 1
            clipped += norm > 1
            gradient_sum += norm
            max_norm = max(max_norm, norm)
            if update % 25 == 0 or update == (epoch - 1) * UPDATES + 1:
                emit(event='train_progress', epoch=epoch, update=update, loss=loss_sum / (index + 1),
                     gradient_norm=norm, lr={g['name']: g['lr'] for g in optimizer.param_groups})
        except (RuntimeError, FloatingPointError) as error:
            emit(event='training_failure', epoch=epoch, update=update, microbatch=index, error=str(error))
            raise
    if update != epoch * UPDATES:
        raise ValueError(f'Unexpected completed update count {update}')
    return dict(train_loss=loss_sum / (UPDATES * ACCUM), fraction_clipped=clipped / UPDATES,
                gradient_norm_mean=gradient_sum / UPDATES, gradient_norm_max=max_norm,
                protected_rms=protected_sum / UPDATES, ordinary_rms=ordinary_sum / UPDATES,
                sampled_branch_gradient_norms={k: dict(min=min(v), mean=sum(v)/len(v), max=max(v))
                                               for k, v in branch_norms.items()})


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def run(args, root):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a Slurm GPU allocation')
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda')
    model = make_model(args.fusion, args.seed).to(device)
    optimizer = make_optimizer(model)
    policy = evaluation_policy(args)
    sources = {p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    config = dict(recipe(args), run=str(root), source_hashes=sources,
                  torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    latest = resolve_latest(root)
    history, best, completed, update = [], {}, 0, 0
    if args.resume:
        if latest is None:
            raise ValueError('No complete same-run checkpoint')
        pointer = root / 'latest.json'
        if pointer.exists():
            previous = json.loads(pointer.read_text())
            if previous['path'] == str(latest) and previous['sha256'] != file_sha256(latest):
                raise ValueError('Resume checksum mismatch')
        state = shared.load_checkpoint(latest, device)
        validate_resume_config(state, config)
        model.load_state_dict(state['model_state_dict'])
        ema = deepcopy(model).eval().requires_grad_(False)
        ema.load_state_dict(state['ema_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        if [g['name'] for g in optimizer.param_groups] != list(PEAKS):
            raise ValueError('Incompatible optimizer groups')
        shared.optimizer_to_device(optimizer, device)
        completed, update, history, best = (state[k] for k in ('epoch', 'optimizer_update', 'history', 'best'))
        provenance = state['initialization']
        shared.restore_rng(state['rng_state'])
        for record in history[-1]['inference'].values():
            load_inference(record['artifact'], record['artifact_sha256'])
        publish(root, latest, state)
    else:
        if latest or (root / 'initialization.json').exists():
            raise ValueError('Fresh runs require an unused output path')
        provenance = initialize(model, read_teacher(), 'direct')
        provenance['teacher_path'] = str(TEACHER)
        ema = deepcopy(model).eval().requires_grad_(False)
        atomic_json(config, root / 'config.json')
        atomic_json(provenance, root / 'initialization.json')

    train, valid, _ = shared.make_loaders(args.dataset, BATCH, 0)
    if len(train) // ACCUM != UPDATES or len(valid.dataset) != 50000:
        raise ValueError('Unexpected dataset/update count')
    calibration, calibration_hash = calibration_factory(train.dataset, policy, shared.seed_worker)
    validation = DataLoader(valid.dataset, batch_size=32, num_workers=args.calibration_workers,
                            pin_memory=True, worker_init_fn=shared.seed_worker,
                            generator=torch.Generator().manual_seed(734))
    criterion = nn.CrossEntropyLoss(label_smoothing=.1)
    interrupted = False

    def handle_signal(*_):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGUSR1, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    emit(event='run_start', architecture='B', fusion=args.fusion, initializer='direct',
         completed_epoch=completed, update=update, horizon=EPOCHS, cap=args.cap)
    if args.initial_validation and not args.resume:
        diagnostics = initial_checks(model, epoch_loader(train.dataset, args.seed, 0, 0), criterion, device)
        # The initial EMA is identical to raw. Validate one independently calibrated raw export.
        identity = dict(epoch=0, weights='raw', run=str(root), architecture='B', fusion=args.fusion,
                        initializer='direct', calibration_indices_sha256=calibration_hash)
        initial = export_and_evaluate(model, calibration, validation,
                                      lambda m, batches: shared.evaluate(m, batches, criterion, device, False),
                                      root / 'inference', identity, policy, device)
        atomic_json(dict(diagnostics, inference=initial), root / 'initial_validation.json')
        emit(event='initial_validation', **diagnostics, metrics=initial['metrics'])
    end_time = shared.slurm_allocation_end_time()
    prior_seconds = history[-1]['elapsed_seconds'] if history else 2700
    for epoch in range(completed + 1, args.cap + 1):
        if interrupted or (end_time and end_time - time.time() < prior_seconds * 1.15 + 900):
            emit(event='boundary_stop', epoch=epoch - 1, update=update, signal=interrupted)
            break
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        diagnostics = training_epoch(model, ema, optimizer, epoch_loader(train.dataset, args.seed, epoch, args.workers),
                                     criterion, device, update, epoch)
        update = epoch * UPDATES
        train_seconds = time.monotonic() - start
        identity = dict(epoch=epoch, optimizer_update=update, run=str(root), architecture='B', fusion=args.fusion,
                        initializer='direct', calibration_indices_sha256=calibration_hash)
        records = evaluate_epoch(model, ema, (calibration, validation), root, identity, policy, criterion, device)
        for role, record in records.items():
            if role not in best or record['metrics']['top1'] > best[role]['metrics']['top1']:
                best[role] = record
        prior_seconds = time.monotonic() - start
        row = dict(diagnostics, epoch=epoch, optimizer_update=update, slurm_job=os.getenv('SLURM_JOB_ID'),
                   raw=records['raw']['metrics'], ema=records['ema']['metrics'], inference=records,
                   lr={g['name']: g['lr'] for g in optimizer.param_groups}, elapsed_seconds=prior_seconds,
                   train_seconds=train_seconds, train_images_per_second=UPDATES * BATCH * ACCUM / train_seconds,
                   peak_gpu_bytes=torch.cuda.max_memory_allocated())
        require_finite(row, 'epoch metrics')
        history.append(row)
        state = dict(checkpoint_kind='training_resume', schema_version=1, epoch=epoch, optimizer_update=update,
                     config=config, initialization=provenance, history=history, best=best,
                     rng_state=shared.rng_state(torch.Generator().manual_seed(args.seed * 100003 + (epoch + 1) * 2)),
                     sampler=dict(seed=args.seed, next_epoch=epoch + 1),
                     scheduler_state_dict=dict(total_updates=EPOCHS * UPDATES, update=update, peaks=PEAKS),
                     model_state_dict=model.state_dict(), ema_state_dict=ema.state_dict(),
                     optimizer_state_dict=optimizer.state_dict())
        path = root / 'checkpoints' / f'epoch_{epoch:03d}.pth'
        shared.atomic_torch_save(state, path)
        publish(root, path, state)
        emit(event='epoch_complete', **{k: v for k, v in row.items() if k != 'inference'})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--fusion', choices=FUSION_MODES, default=DEFAULT_FUSION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--enable-training', action='store_true')
    parser.add_argument('--dataset', type=Path, default=Path(shared.DATASET_ROOT_DEFAULT))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cap', type=int, default=EPOCHS)
    parser.add_argument('--initial-validation', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.cap <= EPOCHS or args.workers < 0 or args.seed < 0 or (args.resume and args.initial_validation):
        parser.error('Invalid cap, seed, workers, or initialization/resume combination')
    args.calibration_images = 16384
    args.calibration_batch_size = args.evaluation_batch_size = 32
    args.calibration_workers = 2
    if args.dry_run:
        if args.resume or args.initial_validation:
            parser.error('Dry-run only verifies fresh configuration')
        data, files = shared.prepared_data_files(args.dataset)
        manifest = json.loads((data / 'manifest.json').read_text())
        if (manifest['splits'] != {'train': shared.TRAIN_SIZE, 'validation': 50000}
                or len(files['train']) != 40 or len(files['validation']) != 2
                or shared.TRAIN_SIZE // (BATCH * ACCUM) != UPDATES):
            raise ValueError('Dataset size or accumulation does not match schedule')
        model = make_model(args.fusion, args.seed)
        transfer = initialize(model, read_teacher(), 'direct')
        emit(event='dry_run', config=recipe(args), mapped_tensors=transfer['state_tensors'],
             transferred_parameters=transfer['trainable_parameters'], start_epoch=0, start_update=0,
             first_lr={k: schedule(1,v) for k,v in PEAKS.items()},
             final_lr={k: schedule(UPDATES*EPOCHS,v) for k,v in PEAKS.items()})
        return
    if not os.getenv('SLURM_JOB_ID'):
        parser.error('Training requires a Slurm allocation')
    root = args.run.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, root)


if __name__ == '__main__':
    main()
