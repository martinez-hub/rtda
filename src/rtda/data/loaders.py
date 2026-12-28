"""DataLoader construction for every supported dataset."""

from __future__ import annotations

import random
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from rtda.data.cifar import CIFAR10CDataset, cifar10_base, train_preaugment
from rtda.data.image_folder import geometric_preaugment, has_val_folder, image_folder_base
from rtda.data.views import ContrastShift, MultiViewDataset, build_view_fns
from rtda.utils.config import get_normalization


def build_preprocess(cfg: dict):
    mean, std = get_normalization(cfg)
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def holdout_indices(labels, fraction: float) -> tuple[list[int], list[int]]:
    """Split indices into (train, val), holding out the same fraction of every class.

    The split is fixed: it does not depend on the training seed, so runs with different
    seeds or settings are always compared on the same images.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(0)
    val = []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        val.extend(indices[: max(1, round(len(indices) * fraction))].tolist())
    train = np.setdiff1d(np.arange(len(labels)), val)
    return train.tolist(), sorted(val)


def _base_dataset(cfg: dict, split: str):
    """Return the images of split: train, val or test.

    Validation images come from <data_root>/val when it exists, and otherwise from
    holding out dataset.val_fraction of the training images.
    """
    is_folder = cfg["dataset"].get("name", "cifar10") == "image_folder"
    val_folder = is_folder and has_val_folder(cfg)
    if split == "test" or (split == "val" and val_folder):
        return image_folder_base(cfg, split) if is_folder else cifar10_base(cfg, train=False)

    base = image_folder_base(cfg, "train") if is_folder else cifar10_base(cfg, train=True)
    fraction = 0.0 if val_folder else float(cfg["dataset"].get("val_fraction", 0))
    if fraction == 0:
        if split == "val":
            raise ValueError(
                "No validation images. Add <data_root>/val, split by patient or video, or set "
                "val_fraction if a random split of the training images is safe."
            )
        return base
    train_indices, val_indices = holdout_indices(base.targets, fraction)
    return Subset(base, val_indices if split == "val" else train_indices)


def build_train_loader(cfg: dict, epoch: int = 0) -> DataLoader:
    preprocess = build_preprocess(cfg)
    is_cifar = cfg["dataset"].get("name", "cifar10") == "cifar10"
    # Applied once per image, before the clean, augmented and adversarial versions are made.
    preaugment = train_preaugment() if is_cifar else geometric_preaugment(cfg)
    ds = MultiViewDataset(
        _base_dataset(cfg, "train"),
        preprocess=preprocess,
        view_fns=build_view_fns(cfg, preprocess),
        preaugment=preaugment,
    )
    return DataLoader(ds, shuffle=True, **_loader_kwargs(cfg, epoch=epoch))


def build_eval_loader(cfg: dict, split: str = "test", contrast: float | None = None) -> DataLoader:
    """Loader without augmentation; pass contrast to apply that shift to every image."""
    preprocess = build_preprocess(cfg)
    transform = preprocess if contrast is None else ContrastShift(contrast, preprocess)
    ds = MultiViewDataset(_base_dataset(cfg, split), preprocess=transform)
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
