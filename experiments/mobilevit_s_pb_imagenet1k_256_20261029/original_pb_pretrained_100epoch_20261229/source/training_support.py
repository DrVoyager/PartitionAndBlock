"""Data, EMA and checkpoint helpers from the completed Architecture B trainer."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from numerical_safety import check_checkpoint

DATASET_ID = "benjamin-paine/imagenet-1k-256x256"
DATASET_REVISION = "1bd0400450249a7fe90c0aece37d0d03e7ea956a"
DATASET_ROOT_DEFAULT = os.environ.get("DATASET_ROOT", "/scratch/hlpootheri/imagenet-1k-256x256-1bd0400")
TRAIN_SIZE, VALIDATION_SIZE, NUM_CLASSES, IMAGE_SIZE = 1_281_167, 50_000, 1_000, 256
TRAIN_SHARDS, VALIDATION_SHARDS = 40, 2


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
