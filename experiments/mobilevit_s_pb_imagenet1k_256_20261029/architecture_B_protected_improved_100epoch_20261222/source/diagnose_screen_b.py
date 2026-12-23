"""Read-only analysis of the historical, separately calibrated B exports."""
import argparse
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from calibrated_evaluation import atomic_json, file_sha256, load_inference
from mobilevit_pb import PartitionBlockMobileViTSmall
import train_imagenet1k as shared


def embeddings(model, paths, limit, transform, device):
    features = []
    with torch.no_grad():
        for path in paths:
            count = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=['image', 'label']):
                rows = batch.to_pylist()
                if limit is not None:
                    rows = rows[:limit-count]
                if not rows:
                    break
                with_images = []
                for row in rows:
                    with Image.open(BytesIO(row['image']['bytes'])) as image:
                        with_images.append(transform(image.convert('RGB')))
                p, o = model.forward_parts(torch.stack(with_images).to(device))
                features.append((p.cpu(), o.cpu(), torch.tensor([row['label'] for row in rows])))
                count += len(rows)
                if limit is not None and count >= limit:
                    break
    return tuple(torch.cat(group) for group in zip(*features))


def distribution(values):
    centered = values - values.mean(0)
    unit = F.normalize(centered, dim=0)
    corr = unit.T @ unit
    off_diag = ~torch.eye(corr.size(0), dtype=torch.bool)
    return dict(rms=values.square().mean().sqrt().item(),
                norm_p05_p50_p95=torch.quantile(values.norm(dim=1), torch.tensor([.05,.5,.95])).tolist(),
                activation_p01_p50_p99=torch.quantile(values.flatten(), torch.tensor([.01,.5,.99])).tolist(),
                mean_component_variance=centered.square().mean().item(),
                mean_abs_component_correlation=corr[off_diag].abs().mean().item(),
                near_constant_components=int((centered.square().mean(0) < 1e-10).sum()))


def ridge_probe(train, labels, valid, target):
    # One deterministic, training-only closed-form fit per branch.
    double = train.double()
    mean, std = double.mean(0), double.std(0, unbiased=False).clamp_min(1e-6)
    x = (double-mean) / std
    y = F.one_hot(labels, 1000).double()
    prior = y.mean(0)
    weight = torch.linalg.solve(x.T @ x + .01 * len(x) * torch.eye(256, dtype=x.dtype), x.T @ (y-prior))
    pred = (((valid.double()-mean)/std) @ weight + prior).argmax(1)
    return dict(top1=(pred == target).double().mean().item()*100, train_samples=len(labels),
                classes_seen=int(labels.unique().numel()))


def compare(model, train, valid, probe):
    model.cpu()
    p, o, labels = valid
    train_p, train_o, train_labels = train
    order = torch.randperm(len(p), generator=torch.Generator().manual_seed(421))
    swap = torch.empty_like(order)
    swap[order] = order.roll(1)
    full = model.fusion(p, o).detach()
    results = {}
    for name, x, y in [('full',p,o), ('protected_mean',train_p.mean(0).expand_as(p),o),
                       ('protected_shuffled',p[swap],o), ('ordinary_mean',p,train_o.mean(0).expand_as(o))]:
        with torch.no_grad():
            logits = model.fusion(x, y)
            results[name] = dict(top1=100*(logits.argmax(1)==labels).float().mean().item(),
                                 ce=F.cross_entropy(logits,labels,label_smoothing=.1).item(),
                                 changed_predictions=int((logits.argmax(1)!=full.argmax(1)).sum()),
                                 logit_delta_rms=(logits-full).square().mean().sqrt().item())
    p_leaf, o_leaf = p.detach().requires_grad_(), o.detach().requires_grad_()
    gradients = torch.autograd.grad(F.cross_entropy(model.fusion(p_leaf,o_leaf),labels,
                                                     reduction='sum',label_smoothing=.1), (p_leaf,o_leaf))
    w = model.fusion.merge[0].weight.detach()
    def branch(values, gradient, weight):
        return dict(distribution(values), input_weight_norm=weight.norm().item(),
                    preactivation_rms=F.linear(values,weight).square().mean().sqrt().item(),
                    input_gradient_norm_mean=gradient.norm(dim=1).mean().item())
    results.update(protected=branch(p,gradients[0],w[:,:256]), ordinary=branch(o,gradients[1],w[:,256:]))
    if probe:
        results['probe'] = dict(protected=ridge_probe(train_p,train_labels,p,labels),
                                ordinary=ridge_probe(train_o,train_labels,o,labels))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=Path(shared.DATASET_ROOT_DEFAULT))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-per-shard', type=int, default=4)
    parser.add_argument('--validation-per-shard', type=int, default=64)
    parser.add_argument('--full-validation', action='store_true')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--fit-probe', action='store_true')
    args = parser.parse_args()
    if args.output.exists() or args.train_per_shard < 1 or args.validation_per_shard < 1:
        parser.error('Use a fresh output path and positive sample sizes')
    _, paths = shared.prepared_data_files(args.dataset)
    pointer = json.loads((args.screen/'latest.json').read_text())
    if pointer['epoch'] != 5 or file_sha256(pointer['path']) != pointer['sha256']:
        raise ValueError('Historical B checkpoint failed verification')
    metrics = json.loads((args.screen/'metrics.json').read_text())[-1]
    _, transform = shared.build_transforms()
    report = dict(source=pointer, sampling='first rows per shard, validation shard/row order preserved',
                  full_validation=args.full_validation, roles={}, historical_metrics={w:metrics[w] for w in ('raw','ema')})
    for role in ('raw','ema'):
        rec = metrics['inference'][role]
        if rec['identity']['epoch'] != 5 or rec['identity']['weights'] != role:
            raise ValueError('Unexpected historical inference provenance')
        model = PartitionBlockMobileViTSmall(protected_pool_size=3).eval()
        model.load_state_dict(load_inference(rec['artifact'],rec['artifact_sha256'])['model_state_dict'])
        model.to(args.device)
        train = embeddings(model, paths['train'], args.train_per_shard, transform, args.device)
        valid = embeddings(model, paths['validation'], None if args.full_validation else args.validation_per_shard,
                           transform, args.device)
        if args.full_validation and len(valid[2]) != 50000:
            raise ValueError('Expected full 50000-image validation')
        report['sizes'] = dict(train=len(train[2]), validation=len(valid[2]), validation_classes=int(valid[2].unique().numel()))
        report['roles'][role] = compare(model,train,valid,args.fit_probe)
    atomic_json(report,args.output)


if __name__ == '__main__':
    main()
