"""Train MobileViT-v1 Small from scratch on prepared ImageNet-1k 256x256 data."""
import argparse
import json
import math
import os
import random
import signal
import socket
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from mobilevit_pb import PB_SOURCE_COMMIT, PartitionBlockMobileViTSmall, parameter_count
from numerical_safety import check_checkpoint, check_numerical_policy, require_finite, safe_optimizer_step
from calibrated_evaluation import (calibration_factory, evaluation_policy, export_and_evaluate,
                                   file_sha256, load_best, publish_best)

DATASET_ID = "benjamin-paine/imagenet-1k-256x256"
DATASET_REVISION = "1bd0400450249a7fe90c0aece37d0d03e7ea956a"
DATASET_ROOT_DEFAULT = os.environ.get("DATASET_ROOT", "/scratch/hlpootheri/imagenet-1k-256x256-1bd0400")
TRAIN_SIZE, VALIDATION_SIZE, NUM_CLASSES, IMAGE_SIZE = 1_281_167, 50_000, 1_000, 256
TRAIN_SHARDS, VALIDATION_SHARDS = 40, 2
VARIANT = "mobilevit_s_pb"
TOTAL_EPOCHS = 200
EMA_DECAY = 0.9995
TARGET_PARAMETERS = 7_000_000
OPTIMIZER_NAME = "adamw"
SCHEDULER_NAME = "warmup_cosine_by_update"
WARMUP_UPDATES = 3000
START_LR, PEAK_LR, END_LR = 2e-4, 2e-3, 2e-4


def slurm_allocation_end_time(environ=None):
    """Return Slurm's absolute allocation end time, or None outside Slurm."""
    environ = os.environ if environ is None else environ
    value = environ.get("SLURM_JOB_END_TIME")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid SLURM_JOB_END_TIME: {value!r}")


def epoch_boundary_stop_reason(signal_requested, now, allocation_end, safety_margin,
                               measured_epoch_seconds):
    """Decide whether to stop after a saved epoch before starting another."""
    if signal_requested:
        return "received termination signal"
    if allocation_end is None or measured_epoch_seconds is None:
        return None
    remaining = allocation_end - now
    required = max(0.0, measured_epoch_seconds) + max(0, safety_margin)
    if remaining < required:
        return (f"insufficient allocation time: {remaining:.1f}s remaining, "
                f"estimated next epoch {measured_epoch_seconds:.1f}s, "
                f"safety margin {safety_margin}s")
    return None


class ImageNet256Dataset(Dataset):
    def __init__(self, split, transform):
        self.split, self.transform = split, transform

    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):
        row = self.split[index]
        label = int(row["label"])
        if not 0 <= label < NUM_CLASSES:
            raise ValueError(f"Invalid label at sample {index}: {label}")
        return self.transform(row["image"].convert("RGB")), label


def prepared_data_files(root):
    root = Path(root).expanduser().resolve()
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing prepared dataset manifest: {manifest}")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if metadata.get("dataset_id") != DATASET_ID or metadata.get("revision") != DATASET_REVISION:
        raise ValueError("Prepared dataset identity/revision does not match this experiment")
    data = root / "snapshot" / "data"
    train = sorted(data.glob("train-*.parquet"))
    valid = sorted(data.glob("validation-*.parquet"))
    if len(train) != TRAIN_SHARDS or len(valid) != VALIDATION_SHARDS:
        raise FileNotFoundError(
            f"Expected {TRAIN_SHARDS} train and {VALIDATION_SHARDS} validation parquet shards"
        )
    return root, {"train": [str(p) for p in train], "validation": [str(p) for p in valid]}


def build_transforms():
    normalize = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    train = transforms.Compose((transforms.RandomResizedCrop(IMAGE_SIZE),
                                transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize))
    valid = transforms.Compose((transforms.ToTensor(), normalize))
    return train, valid


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(root, batch_size, workers, generator_state=None):
    from datasets import load_dataset
    root, files = prepared_data_files(root)
    splits = load_dataset("parquet", data_files=files, cache_dir=str(root / "datasets_cache"))
    if len(splits["train"]) != TRAIN_SIZE or len(splits["validation"]) != VALIDATION_SIZE:
        raise ValueError("Prepared dataset row counts do not match ImageNet-1k")
    train_tf, valid_tf = build_transforms()
    generator = torch.Generator()
    generator.set_state(_cpu_byte_tensor(generator_state)) if generator_state is not None else generator.manual_seed(0)
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=workers > 0, worker_init_fn=seed_worker)
    if workers > 0:
        common["prefetch_factor"] = 2
    valid = DataLoader(ImageNet256Dataset(splits["validation"], valid_tf), shuffle=False, **common)
    train = DataLoader(ImageNet256Dataset(splits["train"], train_tf), shuffle=True,
                       generator=generator, drop_last=True, **common)
    return train, valid, generator


def lr_for_update(update, total_updates, warmup_updates=WARMUP_UPDATES,
                  start=START_LR, peak=PEAK_LR, end=END_LR):
    if update <= 0:
        return start
    if update <= warmup_updates:
        return start + (peak - start) * update / warmup_updates
    progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
    progress = min(1.0, max(0.0, progress))
    return end + 0.5 * (peak - end) * (1.0 + np.cos(np.pi * progress))


def checkpoint_compatibility(args, checkpoint):
    saved = checkpoint.get("config", {})
    if saved.get('lr_multiplier', 1.0) != args.lr_multiplier:
        raise ValueError('Incompatible checkpoint lr_multiplier; explicit migration required')
    if saved.get('pilot_policy') != ('batch32_pilot_v1' if args.pilot_gate else None):
        raise ValueError('Incompatible checkpoint pilot_policy; explicit migration required')
    if checkpoint.get('checkpoint_kind') == 'calibrated_inference':
        raise ValueError('Inference-only checkpoint cannot resume training')
    if saved.get('evaluation_policy') is not None and saved['evaluation_policy'] != evaluation_policy(args):
        raise ValueError('Incompatible checkpoint evaluation_policy')
    check_numerical_policy(saved, args.amp, args.max_grad_norm)
    expected_updates = (TRAIN_SIZE // args.effective_batch_size) * args.epochs
    expected = {
        "model_type": "mobilevit_s_pb", "pb_source_commit": PB_SOURCE_COMMIT,
        "split_name": "stem", "split_feature_shape": [16, 128, 128],
        "mask_side": 42, "mask_fill": "learned", "protected_width": 1.0,
        "protected_pool_size": 2, "protected_embedding_dim": 256,
        "ordinary_embedding_dim": 256,
        "variant": VARIANT,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
        "epochs": args.epochs,
        "total_epochs": args.epochs,
        "total_updates": expected_updates,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "effective_batch_size": args.effective_batch_size,
        "ema_decay": args.ema_decay,
        "optimizer": OPTIMIZER_NAME,
        "scheduler": SCHEDULER_NAME,
        "warmup_updates": WARMUP_UPDATES,
        "start_lr": START_LR,
        "peak_lr": PEAK_LR,
        "end_lr": END_LR,
    }
    for key, wanted in expected.items():
        actual = saved.get(key)
        if actual != wanted:
            raise ValueError(
                f"Incompatible checkpoint setting {key}: saved={actual!r}, expected={wanted!r}"
            )
    scheduler = checkpoint.get("scheduler_state_dict", {})
    expected_updates = (TRAIN_SIZE // args.effective_batch_size) * args.epochs
    for key, wanted in (("total_epochs", args.epochs), ("total_updates", expected_updates)):
        if scheduler.get(key) != wanted:
            raise ValueError(
                f"Incompatible checkpoint scheduler setting {key}: "
                f"saved={scheduler.get(key)!r}, expected={wanted!r}"
            )
    if checkpoint.get("total_epochs") != args.epochs:
        raise ValueError(
            f"Incompatible checkpoint setting total_epochs: "
            f"saved={checkpoint.get('total_epochs')!r}, expected={args.epochs!r}"
        )
    if checkpoint.get("image_size") != IMAGE_SIZE or checkpoint.get("num_classes") != NUM_CLASSES:
        raise ValueError("Checkpoint input resolution or class count is incompatible")
    if checkpoint.get("model_type") != "mobilevit_s_pb":
        raise ValueError("Baseline-only or non-P&B checkpoint is incompatible")


def ensure_fresh_output_paths(checkpoint_dir, metrics_file):
    """Reject a fresh run before touching any experiment output."""
    checkpoint_dir = Path(checkpoint_dir)
    metrics_file = Path(metrics_file)
    if checkpoint_dir.exists():
        if not checkpoint_dir.is_dir():
            raise FileExistsError(f"Checkpoint path is not a directory: {checkpoint_dir}")
        if any(checkpoint_dir.iterdir()):
            raise FileExistsError(
                f"Outputs already exist; use --resume with a compatible checkpoint: {checkpoint_dir}"
            )
    if metrics_file.exists():
        raise FileExistsError(
            f"Outputs already exist; use --resume with a compatible checkpoint: {metrics_file}"
        )


def reconcile_metrics(path, checkpoint_epoch):
    """Keep only valid records through the checkpoint epoch, deduplicated by epoch."""
    path = Path(path)
    if not path.exists():
        return set()
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        epoch = int(record["epoch"])
        if checkpoint_epoch is None or epoch <= checkpoint_epoch:
            records[epoch] = record
    path.write_text(
        "".join(json.dumps(records[e], sort_keys=True) + "\n" for e in sorted(records)),
        encoding="utf-8",
    )
    return set(records)


def append_metric_once(path, record, existing_epochs):
    epoch = int(record["epoch"])
    path = Path(path)
    lock_path = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + 60
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for metrics lock: {lock_path}")
            time.sleep(0.05)
    try:
        written_epochs = set(existing_epochs)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    written_epochs.add(int(json.loads(line)["epoch"]))
        if epoch not in written_epochs:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
            existing_epochs.add(epoch)
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def set_lr(optimizer, value):
    for group in optimizer.param_groups:
        group["lr"] = value


def update_ema(ema_model, model, decay):
    """Update an EMA model, including floating buffers and integer BN counters."""
    ema_model.eval()
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    with torch.no_grad():
        ema = ema_model.state_dict()
        for key, value in model.state_dict().items():
            if torch.is_floating_point(value):
                ema[key].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                ema[key].copy_(value)


def model_from_state(model, state):
    model.load_state_dict(state)
    return model


def atomic_torch_save(state, path):
    if isinstance(state, dict) and "model_state_dict" in state:
        check_checkpoint(state)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def load_checkpoint(path, device):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    check_checkpoint(checkpoint)
    return checkpoint


def optimizer_to_device(optimizer, device):
    """Move optimizer state tensors to the device holding their parameters."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _cpu_byte_tensor(value):
    """Return a detached CPU ByteTensor suitable for PyTorch RNG APIs."""
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach().to(device="cpu", dtype=torch.uint8).contiguous()


def topk_correct(logits, labels):
    pred = logits.topk(5, dim=1).indices
    return ((pred[:, :1] == labels[:, None]).any(1).sum().item(),
            (pred == labels[:, None]).any(1).sum().item())


def evaluate(model, loader, criterion, device, amp, predictions_path=None):
    model.eval(); loss_sum = top1 = top5 = total = 0
    correctness, validation_labels = [], []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            require_finite(images, "validation images")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
                logits = model(images); loss = criterion(logits, labels)
            require_finite(logits, "validation logits")
            require_finite(loss, "validation loss")
            n = labels.size(0); c1, c5 = topk_correct(logits, labels)
            if predictions_path is not None:
                correctness.append((logits.argmax(1) == labels).cpu().numpy())
                validation_labels.append(labels.cpu().numpy())
            loss_sum += loss.item() * n; top1 += c1; top5 += c5; total += n
    if predictions_path is not None:
        from pilot_gate import save_predictions
        save_predictions(predictions_path, correctness, validation_labels)
    return {"loss": loss_sum / total, "top1": 100 * top1 / total, "top5": 100 * top5 / total}


def rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "loader": generator.get_state()}


def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(_cpu_byte_tensor(state["torch"]))
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all([_cpu_byte_tensor(value) for value in state["cuda"]])


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, default=Path(DATASET_ROOT_DEFAULT))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("full_200epoch/checkpoints"))
    p.add_argument("--metrics-file", type=Path, default=Path("full_200epoch/logs/metrics.jsonl"))
    p.add_argument("--epochs", type=int, default=TOTAL_EPOCHS); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--accumulation-steps", type=int, default=8); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--effective-batch-size", type=int, default=1024)
    p.add_argument("--resume", action="store_true"); p.add_argument("--checkpoint", type=Path)
    p.add_argument("--ema-decay", type=float, default=EMA_DECAY)
    p.add_argument("--amp", action="store_true", default=True); p.add_argument("--no-amp", action="store_false", dest="amp")
    p.add_argument("--stop-before-seconds", type=int, default=900); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--log-every-updates", type=int, default=25)
    p.add_argument('--calibration-images', type=int, default=16384)
    p.add_argument('--calibration-batch-size', type=int, default=32)
    p.add_argument('--calibration-workers', type=int, default=2)
    p.add_argument('--evaluation-batch-size', type=int, default=32)
    p.add_argument('--lr-multiplier', type=float, default=1.0)
    p.add_argument('--pilot-gate', action='store_true')
    p.add_argument("--max-updates-this-run", type=int, default=None,
                   help="Bound a validation run; do not publish a partial epoch as a complete checkpoint.")
    args = p.parse_args(argv)
    if not math.isfinite(args.lr_multiplier) or args.lr_multiplier <= 0:
        p.error('lr-multiplier must be finite and positive')
    if args.pilot_gate and (args.batch_size != 32 or args.accumulation_steps != 32 or args.lr_multiplier != .1 or args.amp):
        p.error('Pilot requires batch 32, accumulation 32, LR multiplier 0.1 and FP32')
    if args.epochs < 1 or args.batch_size < 1 or args.accumulation_steps < 1:
        p.error("epochs, batch-size, and accumulation-steps must be positive")
    if args.effective_batch_size < 1 or args.batch_size * args.accumulation_steps != args.effective_batch_size:
        p.error("batch-size multiplied by accumulation-steps must equal effective-batch-size")
    if not 0.0 < args.ema_decay < 1.0:
        p.error("ema-decay must be between 0 and 1")
    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0:
        p.error("max-grad-norm must be finite and positive")
    if args.log_every_updates < 1 or (args.max_updates_this_run is not None and args.max_updates_this_run < 1):
        p.error("log-every-updates and max-updates-this-run must be positive")
    if not 1 <= args.calibration_images <= TRAIN_SIZE or args.calibration_batch_size < 1 or args.evaluation_batch_size < 1 or args.calibration_workers < 0:
        p.error('Invalid calibration or evaluation loader configuration')
    return args


def main(argv=None):
    args = parse_args(argv); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PartitionBlockMobileViTSmall(num_classes=NUM_CLASSES).to(device)
    params = parameter_count(model)
    if not 5_800_000 <= params <= 6_600_000:
        raise RuntimeError(f"Unexpected parameter count: {params}")
    total_updates = (TRAIN_SIZE // args.effective_batch_size) * args.epochs
    checkpoint_dir, last_path = args.checkpoint_dir, args.checkpoint_dir / "mobilevit_s_imagenet1k_last.pth"
    inference_dir = checkpoint_dir.parent / 'inference_train_bn_v1'
    external_checkpoint = bool(args.checkpoint and args.checkpoint.resolve().parent != checkpoint_dir.resolve())
    if not args.resume or external_checkpoint:
        ensure_fresh_output_paths(checkpoint_dir, args.metrics_file)
    ckpt = load_checkpoint(args.checkpoint or last_path, device) if args.resume else None
    if ckpt:
        checkpoint_compatibility(args, ckpt)
        for key, expected in (("dataset_id", DATASET_ID), ("dataset_revision", DATASET_REVISION),
                              ("variant", VARIANT), ("num_classes", NUM_CLASSES)):
            if ckpt.get(key) != expected: raise ValueError(f"Checkpoint identity mismatch: {key}")
        model.load_state_dict(ckpt["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    scheduler = {"name": SCHEDULER_NAME, "total_epochs": args.epochs,
                 "total_updates": total_updates, "warmup_updates": WARMUP_UPDATES,
                 "min_lr": END_LR, "max_lr": PEAK_LR}
    ema_model = deepcopy(model).to(device)
    ema_model.load_state_dict(model.state_dict())
    start_epoch = update_count = 0; best_raw = best_ema = -1.0
    if ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"]); optimizer_to_device(optimizer, device)
        model.load_state_dict(ckpt["model_state_dict"])
        ema_model.load_state_dict(ckpt["ema_state_dict"]); start_epoch = ckpt["epoch"]
        update_count = ckpt["optimizer_update"]; best_raw = ckpt["best_raw_top1"]; best_ema = ckpt["best_ema_top1"]
        restore_rng(ckpt["rng_state"])
    train_loader, valid_loader, generator = make_loaders(args.dataset_root, args.batch_size, args.workers,
                                                          ckpt.get("rng_state", {}).get("loader") if ckpt else None)
    policy = evaluation_policy(args)
    make_calibration, index_sha = calibration_factory(train_loader.dataset, policy, seed_worker)
    valid_loader = DataLoader(valid_loader.dataset, batch_size=args.evaluation_batch_size,
                              shuffle=False, num_workers=args.calibration_workers,
                              worker_init_fn=seed_worker, pin_memory=device.type == 'cuda',
                              generator=torch.Generator().manual_seed(734))
    source_path = args.checkpoint or last_path
    source_identity = dict(path=str(source_path.resolve()), sha256=file_sha256(source_path)) if ckpt else None
    legacy_best = ckpt.get('legacy_best_top1', dict(raw=best_raw, ema=best_ema)) if ckpt else dict(raw=-1., ema=-1.)
    best_records = {}
    for weights in ('raw', 'ema'):
        saved_record = (ckpt or {}).get('calibrated_best', {}).get(weights)
        if saved_record:
            if saved_record['evaluation_policy'] != policy or saved_record['identity']['epoch'] > start_epoch:
                raise ValueError('Invalid resumed calibrated best metadata')
            publish_best(inference_dir, saved_record)
        best_records[weights] = load_best(inference_dir, weights, policy)
        if best_records[weights] and best_records[weights]['identity']['epoch'] > start_epoch:
            raise ValueError('Best inference manifest is ahead of resume checkpoint')
    best_raw = best_records['raw']['metrics']['top1'] if best_records['raw'] else -1.
    best_ema = best_records['ema']['metrics']['top1'] if best_records['ema'] else -1.
    print(json.dumps({"slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                      "hostname": socket.gethostname(), "pid": os.getpid(),
                      "slurm_ntasks": os.environ.get("SLURM_NTASKS"),
                      "dataloader_workers": args.workers, "dataset_revision": DATASET_REVISION,
                      "parameters": params, "checkpoint_dir": str(checkpoint_dir),
                      "metrics_file": str(args.metrics_file),
        "effective_batch_size": args.effective_batch_size,
                      "ema_decay": args.ema_decay}), flush=True)
    print(json.dumps({"event": "numerical_policy", "amp": args.amp,
                      "max_grad_norm": args.max_grad_norm, "start_epoch": start_epoch,
                      "optimizer_update": update_count,
                      "source_checkpoint": str(args.checkpoint or last_path) if args.resume else None}), flush=True)
    print(json.dumps(dict(event='evaluation_policy', policy=policy,
                          calibration_indices_sha256=index_sha,
                          best_calibrated_top1=dict(raw=best_raw, ema=best_ema))), flush=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1); stop = {"requested": False}
    def request_stop(_sig, _frame): stop["requested"] = True
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGUSR1, request_stop)
    gate_state = deepcopy((ckpt or {}).get('pilot_gate_state'))
    gate_directory = checkpoint_dir.parent / 'pilot_gate'
    if args.pilot_gate:
        from pilot_gate import POLICY, prepare_references
        if not gate_state or gate_state.get('policy') != POLICY or gate_state.get('phase') not in ('pilot', 'accepted'):
            raise ValueError('Missing, changed or stopped pilot state; explicit reviewed migration required')
        prepare_references(gate_state, best_records, model, valid_loader,
                           lambda m, batches, path: evaluate(m, batches, criterion, device, args.amp, path),
                           device, gate_directory, policy)
        print(json.dumps(dict(event='pilot_gate_ready', phase=gate_state['phase'], policy=POLICY)), flush=True)
    config = vars(args).copy(); config.update({"dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "variant": VARIANT, "num_classes": NUM_CLASSES, "parameters": params,
        "epochs": args.epochs, "total_epochs": args.epochs, "total_updates": total_updates,
        "image_size": IMAGE_SIZE, "effective_batch_size": args.effective_batch_size,
        "optimizer": OPTIMIZER_NAME, "scheduler": SCHEDULER_NAME, "warmup_updates": WARMUP_UPDATES,
        "start_lr": START_LR, "peak_lr": PEAK_LR, "end_lr": END_LR,
        "apple_cvnets_commit": PB_SOURCE_COMMIT, "pb_source_commit": PB_SOURCE_COMMIT,
        "model_type": "mobilevit_s_pb", "split_name": "stem", "split_feature_shape": [16,128,128],
        "mask_side": 42, "mask_fill": "learned", "protected_width": 1.0,
        "protected_pool_size": 2, "protected_embedding_dim": 256, "ordinary_embedding_dim": 256,
        "ema_decay": args.ema_decay, "numerics_version": 1,
        "source_checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "evaluation_policy": policy,
        'pilot_policy': 'batch32_pilot_v1' if args.pilot_gate else None,
        'checkpoint_migration': (ckpt or {}).get('checkpoint_migration')})
    checkpoint_dir.mkdir(parents=True, exist_ok=True); args.metrics_file.parent.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "run_config.json").write_text(json.dumps(config, default=str, indent=2) + "\n", encoding="utf-8")
    existing_epochs = reconcile_metrics(args.metrics_file, ckpt["epoch"] if ckpt else None)
    allocation_end = slurm_allocation_end_time()
    previous_epoch_seconds = None
    initial_update = update_count
    for epoch in range(start_epoch, args.epochs):
        epoch_started = time.monotonic()
        model.train(); optimizer.zero_grad(set_to_none=True)
        discarded = TRAIN_SIZE - (len(train_loader) // args.accumulation_steps) * args.effective_batch_size
        running_loss_sum = 0.0; running_samples = 0
        accumulation_loss_sum = 0.0; accumulation_samples = 0
        for index, (images, labels) in enumerate(train_loader):
            # Do not backpropagate batches whose accumulated update would be discarded.
            if index >= (len(train_loader) // args.accumulation_steps) * args.accumulation_steps:
                break
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            try:
                require_finite(images, "training images")
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels) / args.accumulation_steps
                require_finite(logits, "training logits")
                require_finite(loss, "training loss")
                loss.backward()
            except (FloatingPointError, RuntimeError) as error:
                failure_path = checkpoint_dir / "numerical_failure.pt"
                torch.save({"epoch": epoch + 1, "microbatch": index,
                            "optimizer_update": update_count, "error": str(error),
                            "images": images.detach().cpu(), "labels": labels.detach().cpu(),
                            "model_state_dict": model.state_dict()}, failure_path)
                print(json.dumps({"event": "training_failure", "error": str(error),
                                  "artifact": str(failure_path)}), flush=True)
                raise
            accumulation_loss_sum += loss.item() * args.accumulation_steps * images.size(0)
            accumulation_samples += images.size(0)
            if (index + 1) % args.accumulation_steps == 0:
                running_loss_sum += accumulation_loss_sum
                running_samples += accumulation_samples
                accumulation_loss_sum = 0.0; accumulation_samples = 0
                set_lr(optimizer, args.lr_multiplier * lr_for_update(update_count + 1, total_updates))
                try:
                    gradient_norm = safe_optimizer_step(model, optimizer, args.max_grad_norm)
                except FloatingPointError as error:
                    failure_path = checkpoint_dir / "numerical_failure.pt"
                    torch.save({"epoch": epoch + 1, "microbatch": index,
                                "optimizer_update": update_count, "error": str(error),
                                "images": images.detach().cpu(), "labels": labels.detach().cpu(),
                                "model_state_dict": model.state_dict()}, failure_path)
                    print(json.dumps({"event": "training_failure", "error": str(error),
                                      "artifact": str(failure_path)}), flush=True)
                    raise
                update_count += 1
                update_ema(ema_model, model, args.ema_decay); optimizer.zero_grad(set_to_none=True)
                if update_count % args.log_every_updates == 0 or update_count == initial_update + 1:
                    print(json.dumps({"event": "train_progress", "epoch": epoch + 1,
                                      "optimizer_update": update_count,
                                      "loss": running_loss_sum / max(1, running_samples),
                                      "gradient_norm_before_clip": gradient_norm,
                                      "learning_rate": optimizer.param_groups[0]["lr"]}), flush=True)
                if args.max_updates_this_run is not None and update_count - initial_update >= args.max_updates_this_run:
                    print(json.dumps({"event": "bounded_validation_complete", "updates": update_count - initial_update,
                                      "optimizer_update": update_count, "finite": True}), flush=True)
                    return
        inference_records = {}
        prediction_records = {}
        for weights, training_model in (('raw', model), ('ema', ema_model)):
            prediction_path = gate_directory / f'epoch_{epoch + 1:03d}_{weights}.npz' if args.pilot_gate else None
            identity = dict(epoch=epoch + 1, optimizer_update=update_count, weights=weights,
                            source_checkpoint=source_identity, dataset_id=DATASET_ID,
                            dataset_revision=DATASET_REVISION, model_type='mobilevit_s_pb',
                            pb_source_commit=PB_SOURCE_COMMIT, image_size=IMAGE_SIZE,
                            num_classes=NUM_CLASSES, calibration_indices_sha256=index_sha)
            inference_records[weights] = export_and_evaluate(
                training_model, make_calibration, valid_loader,
                lambda candidate, batches: evaluate(candidate, batches, criterion, device, args.amp, prediction_path),
                inference_dir, identity, policy, device)
            if args.pilot_gate:
                from pilot_gate import prediction_record
                prediction_records[weights] = prediction_record(prediction_path, inference_records[weights], policy)
        raw = inference_records['raw']['metrics']
        ema_metrics = inference_records['ema']['metrics']
        record = {"epoch": epoch + 1, "optimizer_update": update_count, "discarded_samples": discarded,
                  "train_loss": running_loss_sum / max(1, running_samples), "raw": raw, "ema": ema_metrics,
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  'evaluation_policy': policy, 'inference': inference_records}
        require_finite(record, "epoch metrics")
        print(json.dumps(record, allow_nan=False), flush=True)
        for weights, result in inference_records.items():
            if best_records[weights] is None or result['metrics']['top1'] > best_records[weights]['metrics']['top1']:
                best_records[weights] = result
        gate_stop_reason = None
        if args.pilot_gate:
            from pilot_gate import decide
            record['predictions'] = prediction_records
            gate_stop_reason = decide(gate_state, record, best_records['ema']['metrics']['top1'])
            record['gate_phase'] = gate_state['phase']
            print(json.dumps(dict(event='pilot_gate_decision', epoch=epoch + 1,
                                  phase=gate_state['phase'], decision=gate_state.get('decision'),
                                  stop_reason=gate_stop_reason)), flush=True)
        state = {"schema_version": 2, 'checkpoint_kind': 'training_resume',
                 'pilot_gate_state': gate_state,
                 'checkpoint_migration': config.get('checkpoint_migration'),
                 'evaluation_policy': policy, 'calibrated_best': best_records,
                 'latest_inference': inference_records, 'legacy_best_top1': legacy_best,
                 "epoch": epoch + 1, "total_epochs": args.epochs,
                 "optimizer_update": update_count,
                 "best_raw_top1": max(best_raw, raw["top1"]), "best_ema_top1": max(best_ema, ema_metrics["top1"]),
                 "model_state_dict": model.state_dict(), "ema_state_dict": ema_model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler,
                 "scaler_state_dict": None, "rng_state": rng_state(generator), "config": config,
                 "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION, "variant": VARIANT,
                 "model_type": "mobilevit_s_pb", "pb_source_commit": PB_SOURCE_COMMIT,
                 "num_classes": NUM_CLASSES, "image_size": IMAGE_SIZE}
        atomic_torch_save(state, last_path)
        if args.pilot_gate:
            from calibrated_evaluation import atomic_json
            atomic_json(gate_state, gate_directory / 'gate_state.json')
        append_metric_once(args.metrics_file, record, existing_epochs)
        for result in inference_records.values():
            publish_best(inference_dir, result)
        best_raw = best_records['raw']['metrics']['top1']
        best_ema = best_records['ema']['metrics']['top1']
        previous_epoch_seconds = time.monotonic() - epoch_started
        stop_reason = epoch_boundary_stop_reason(
            stop["requested"], time.time(), allocation_end, args.stop_before_seconds,
            previous_epoch_seconds)
        stop_reason = gate_stop_reason or stop_reason
        if stop_reason:
            print(json.dumps({"stop_reason": stop_reason, "completed_epoch": epoch + 1,
                              "optimizer_update": update_count}), flush=True)
            break


if __name__ == "__main__": main()
