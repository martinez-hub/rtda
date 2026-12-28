"""DataLoader construction for every supported dataset."""

from __future__ import annotations

import random
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from rtda.data.cifar import CIFAR10CDataset, cifar10_base, train_preaugment
from rtda.data.image_folder import geometric_preaugment, image_folder_base
from rtda.data.views import ContrastShift, MultiViewDataset, build_view_fns
from rtda.utils.config import get_normalization


def build_preprocess(cfg: dict):
    mean, std = get_normalization(cfg)
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def _base_dataset(cfg: dict, train: bool):
    if cfg["dataset"].get("name", "cifar10") == "image_folder":
        return image_folder_base(cfg, train=train)
    return cifar10_base(cfg, train=train)


def build_train_loader(cfg: dict, epoch: int = 0) -> DataLoader:
    preprocess = build_preprocess(cfg)
    is_cifar = cfg["dataset"].get("name", "cifar10") == "cifar10"
    # Applied once per image, before the clean, augmented and adversarial versions are made.
    preaugment = train_preaugment() if is_cifar else geometric_preaugment(cfg)
    ds = MultiViewDataset(
        _base_dataset(cfg, train=True),
        preprocess=preprocess,
        view_fns=build_view_fns(cfg, preprocess),
        preaugment=preaugment,
    )
    return DataLoader(ds, shuffle=True, **_loader_kwargs(cfg, epoch=epoch))


def build_test_loader(cfg: dict, contrast: float | None = None) -> DataLoader:
    """Test loader; pass contrast to apply that contrast shift to every image."""
    preprocess = build_preprocess(cfg)
    transform = preprocess if contrast is None else ContrastShift(contrast, preprocess)
    ds = MultiViewDataset(_base_dataset(cfg, train=False), preprocess=transform)
    return DataLoader(ds, shuffle=False, **_loader_kwargs(cfg))


def build_cifar10c_loader(cfg: dict, corruption: str, severity: int) -> DataLoader:
    ds = CIFAR10CDataset(
        root=cfg["dataset"]["cifar10c_root"],
        corruption=corruption,
        severity=severity,
        transform=build_preprocess(cfg),
    )
    return DataLoader(ds, shuffle=False, **_loader_kwargs(cfg))


def _seed_worker(worker_id: int, base_seed: int) -> None:
    worker_seed = base_seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _loader_kwargs(cfg: dict, epoch: int = 0) -> dict:
    num_workers = int(cfg["system"]["num_workers"])
    base_seed = int(cfg["system"]["seed"]) + int(epoch)
    generator = torch.Generator()
    generator.manual_seed(base_seed)

    kwargs = {
        "batch_size": cfg["train"]["batch_size"],
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "generator": generator,
        "worker_init_fn": partial(_seed_worker, base_seed=base_seed),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(cfg["system"].get("persistent_workers", True))
        kwargs["prefetch_factor"] = int(cfg["system"].get("prefetch_factor", 2))
    return kwargs
