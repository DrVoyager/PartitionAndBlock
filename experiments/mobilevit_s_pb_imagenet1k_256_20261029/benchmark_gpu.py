"""Bounded real-data MobileViT-S BF16 GPU throughput and memory benchmark."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import nn

from mobilevit_pb import PartitionBlockMobileViTSmall, parameter_count
from train_imagenet1k import DATASET_ROOT_DEFAULT, IMAGE_SIZE, NUM_CLASSES, TRAIN_SIZE, make_loaders


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path(DATASET_ROOT_DEFAULT))
    parser.add_argument("--output-dir", type=Path,
                        default=Path(f"benchmark_gpu_{os.environ.get('SLURM_JOB_ID', 'manual')}"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, default=128)
    parser.add_argument("--warmup-microbatches", type=int, default=10)
    parser.add_argument("--measured-microbatches", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.accumulation_steps < 1:
        parser.error("batch-size and accumulation-steps must be positive")
    if args.warmup_microbatches < 0 or args.measured_microbatches < 1:
        parser.error("warmup-microbatches must be nonnegative and measured-microbatches positive")
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    return args


def refuse_nonempty_output(output_dir):
    output_dir = Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Refusing to reuse nonempty benchmark directory: {output_dir}")


def finite_gradients(model):
    return all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the GPU benchmark")
    refuse_nonempty_output(args.output_dir)
    device = torch.device("cuda")
    model = PartitionBlockMobileViTSmall(num_classes=NUM_CLASSES).to(device).train()
    params = parameter_count(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    train_loader, _, _ = make_loaders(args.dataset_root, args.batch_size, args.workers)
    iterator = iter(train_loader)
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    finite_loss = True
    finite_grads = True
    warmup_times = []
    measured_times = []
    measured_losses = []
    optimizer_updates = 0

    def run_microbatch(index, timed):
        nonlocal finite_loss, finite_grads, optimizer_updates
        images, labels = next(iterator)
        if timed:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = criterion(model(images), labels) / args.accumulation_steps
        finite_loss = finite_loss and bool(torch.isfinite(loss).item())
        loss.backward()
        finite_grads = finite_grads and finite_gradients(model)
        if (index + 1) % args.accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_updates += 1
        if timed:
            torch.cuda.synchronize(device)
            return time.perf_counter() - start, float(loss.detach().cpu())
        return None, float(loss.detach().cpu())

    for index in range(args.warmup_microbatches):
        elapsed, _ = run_microbatch(index, timed=True)
        warmup_times.append(elapsed)
    torch.cuda.synchronize(device)
    for index in range(args.measured_microbatches):
        elapsed, loss = run_microbatch(args.warmup_microbatches + index, timed=True)
        measured_times.append(elapsed)
        measured_losses.append(loss)
    torch.cuda.synchronize(device)

    total_seconds = sum(measured_times)
    warmup_seconds = sum(warmup_times)
    microbatches_per_second = len(measured_times) / total_seconds
    effective_batch_size = args.batch_size * args.accumulation_steps
    updates_per_epoch = TRAIN_SIZE // effective_batch_size
    epoch_microbatches = updates_per_epoch * args.accumulation_steps
    estimated_epoch_seconds = epoch_microbatches / microbatches_per_second
    report = {
        "device": torch.cuda.get_device_name(device), "parameters": params,
        "image_size": IMAGE_SIZE, "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "effective_batch_size": effective_batch_size,
        "warmup_microbatches": args.warmup_microbatches,
        "measured_microbatches": args.measured_microbatches,
        "measured_optimizer_updates": optimizer_updates,
        "warmup_mean_seconds": warmup_seconds / max(1, len(warmup_times)),
        "warmup_microbatches_per_second": (len(warmup_times) / warmup_seconds
                                            if warmup_seconds else None),
        "mean_microbatch_seconds": total_seconds / len(measured_times),
        "microbatches_per_second": microbatches_per_second,
        "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "current_memory_allocated_bytes": torch.cuda.memory_allocated(device),
        "current_memory_reserved_bytes": torch.cuda.memory_reserved(device),
        "finite_loss": finite_loss, "finite_gradients": finite_grads,
        "mean_scaled_loss_value": sum(measured_losses) / len(measured_losses),
        "train_size": TRAIN_SIZE, "optimizer_updates_per_epoch": updates_per_epoch,
        "measured_microbatches_per_epoch": epoch_microbatches,
        "estimated_epoch_seconds": estimated_epoch_seconds,
        "estimated_100_epoch_hours": estimated_epoch_seconds * 100 / 3600.0,
        "dataset_root": str(args.dataset_root.resolve()),
        "output_dir": str(args.output_dir.resolve()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = args.output_dir / "gpu_benchmark.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output_dir / "gpu_benchmark.json")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
