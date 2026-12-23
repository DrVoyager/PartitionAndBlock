"""Persisted, fail-closed full-validation pilot and stagnation decisions."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os

import numpy as np

from calibrated_evaluation import atomic_json, file_sha256, isolated_rng, load_inference


POLICY = dict(version='batch32_pilot_v1', source_epoch=84, pilot_epochs=[85, 86],
              validation_images=50000, raw_target=26.03, ema_target=28.186,
              bootstrap_samples=20000, bootstrap_seed=20261218,
              minimum_gain_pp=1.0, stagnation_gain_pp=0.25, patience_epochs=3,
              # Both final validation losses must improve on the fixed references;
              # neither accuracy nor validation loss may regress from pilot epoch 85.
              stability='epoch86 top1 >= epoch85 and loss <= epoch85 and reference, raw and EMA')


def save_predictions(path, correct, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    correct = np.concatenate(correct).astype(np.bool_)
    labels = np.concatenate(labels).astype(np.int64)
    if correct.shape != labels.shape or correct.ndim != 1 or not len(labels):
        raise ValueError('Invalid validation predictions')
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, correct=correct, labels=labels, indices=np.arange(len(labels)))
    os.replace(temporary, path)


def prediction_record(path, inference, policy):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        labels, indices, correct = data['labels'], data['indices'], data['correct']
        if len(labels) != POLICY['validation_images'] or not np.array_equal(indices, np.arange(len(labels))):
            raise ValueError('Pilot requires all 50000 validation images in canonical order')
        score = float(100 * correct.mean())
        if abs(score - inference['metrics']['top1']) > 1e-8:
            raise ValueError('Predictions disagree with reported top1')
        order_sha = hashlib.sha256(labels.tobytes() + indices.tobytes()).hexdigest()
    result = dict(path=str(path.resolve()), sha256=file_sha256(path),
                  label_index_sha256=order_sha, samples=len(labels),
                  artifact=inference['artifact'], artifact_sha256=inference['artifact_sha256'],
                  identity=inference['identity'], evaluation_policy=policy)
    atomic_json(result, path.with_suffix('.json'))
    return result


def paired_interval(reference, candidate):
    if reference['label_index_sha256'] != candidate['label_index_sha256'] or reference['evaluation_policy'] != candidate['evaluation_policy']:
        raise ValueError('Unaligned paired validation')
    arrays = []
    for record in (reference, candidate):
        if file_sha256(record['path']) != record['sha256']:
            raise ValueError('Prediction checksum mismatch')
        with np.load(record['path'], allow_pickle=False) as data:
            arrays.append((data['correct'].copy(), data['labels'].copy(), data['indices'].copy()))
    a, b = arrays
    if not np.array_equal(a[1], b[1]) or not np.array_equal(a[2], b[2]):
        raise ValueError('Unaligned paired labels or indices')
    delta = b[0].astype(np.int8) - a[0].astype(np.int8)
    n = len(delta)
    if n != POLICY['validation_images']:
        raise ValueError('Incomplete validation predictions')
    # Multinomial resampling of the three paired differences is exactly equivalent
    # to resampling the n aligned image pairs, without a huge samples x images array.
    probabilities = [float(np.mean(delta == 1)), float(np.mean(delta == -1)), float(np.mean(delta == 0))]
    draws = np.random.default_rng(POLICY['bootstrap_seed']).multinomial(n, probabilities, size=POLICY['bootstrap_samples'])
    samples = 100 * (draws[:, 0] - draws[:, 1]) / n
    return dict(gain_pp=float(100 * delta.mean()),
                ci95_pp=np.quantile(samples, [.025, .975]).tolist(), samples=n,
                method='paired empirical percentile bootstrap; image uncertainty only')


def prepare_references(state, best_records, model, loader, evaluate, device, directory, policy):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if state.get('references'):
        for record in state['references'].values():
            if file_sha256(record['predictions']['path']) != record['predictions']['sha256']:
                raise ValueError('Saved pilot reference changed')
            load_inference(record['artifact'], record['artifact_sha256'])
        return
    refs = {}
    with isolated_rng():
        candidate = deepcopy(model).to(device).eval()
        for weights, expected_epoch in [('raw', 81), ('ema', 72)]:
            reference = deepcopy(best_records[weights])
            if reference['identity']['epoch'] != expected_epoch or reference['evaluation_policy'] != policy:
                raise ValueError('Wrong fixed pilot reference')
            payload = load_inference(reference['artifact'], reference['artifact_sha256'])
            candidate.load_state_dict(payload['model_state_dict'])
            path = directory / f'reference_{weights}.npz'
            metrics = evaluate(candidate, loader, path)
            for key in ('loss', 'top1', 'top5'):
                if abs(metrics[key] - reference['metrics'][key]) > (1e-4 if key == 'loss' else 1e-8):
                    raise ValueError(f'Reference re-evaluation mismatch: {weights} {key}')
            reference['predictions'] = prediction_record(path, reference, policy)
            refs[weights] = reference
            print(json.dumps(dict(event='pilot_reference_verified', weights=weights, metrics=metrics)), flush=True)
        del candidate
    state['references'] = refs
    atomic_json(state, directory / 'gate_state.json')


def decide(state, record, best_ema):
    """Mutate checkpointed gate state; return a graceful stop reason or None."""
    epoch = record['epoch']
    if state.get('policy') != POLICY:
        raise ValueError('Unknown or modified pilot policy')
    if state['phase'] in ('rejected', 'stagnated'):
        raise ValueError('A stopped gate requires review, not automatic resumption')
    history = state.setdefault('pilot_history', [])
    if state['phase'] == 'pilot':
        if epoch not in POLICY['pilot_epochs'] or epoch != 85 + len(history):
            raise ValueError('Missing or repeated pilot epoch')
        history.append(deepcopy(record))
        if epoch == 85:
            return None
        checks, comparisons = {}, {}
        first = history[0]
        for weights in ('raw', 'ema'):
            reference = state['references'][weights]
            comparison = paired_interval(reference['predictions'], record['predictions'][weights])
            comparisons[weights] = comparison
            metrics = record[weights]
            checks[weights] = bool(
                metrics['top1'] + 1e-9 >= POLICY[f'{weights}_target']
                and comparison['gain_pp'] + 1e-9 >= POLICY['minimum_gain_pp']
                and comparison['ci95_pp'][0] > 0
                and metrics['top1'] + 1e-9 >= first[weights]['top1']
                and metrics['loss'] <= first[weights]['loss'] + 1e-6
                and metrics['loss'] <= reference['metrics']['loss'] + 1e-6)
        accepted = all(checks.values())
        state.update(phase='accepted' if accepted else 'rejected',
                     decision=dict(epoch=epoch, passed=accepted, checks=checks, comparisons=comparisons),
                     anchor_best_ema=best_ema, last_meaningful_epoch=epoch)
        return None if accepted else 'pilot_gate_rejected'
    if state['phase'] != 'accepted':
        raise ValueError('Invalid gate phase')
    if best_ema + 1e-9 >= state['anchor_best_ema'] + POLICY['stagnation_gain_pp']:
        state.update(anchor_best_ema=best_ema, last_meaningful_epoch=epoch)
    if epoch - state['last_meaningful_epoch'] >= POLICY['patience_epochs']:
        state['phase'] = 'stagnated'
        return 'ema_stagnation_gate'
    return None
