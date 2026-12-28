from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms


CIFAR10C_CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
]


class CIFAR10CDataset(Dataset):
    def __init__(self, root: str | Path, corruption: str, severity: int, transform=None) -> None:
        self.root = Path(root)
        self.corruption = corruption
        self.severity = severity
        self.transform = transform

        labels_path = self.root / "labels.npy"
        corruption_path = self.root / f"{corruption}.npy"
        if not labels_path.exists() or not corruption_path.exists():
            raise FileNotFoundError(f"Missing CIFAR-10-C files in {self.root}")

        self.labels = np.load(labels_path)
        arr = np.load(corruption_path)

        start = (severity - 1) * 10000
        end = severity * 10000
        self.images = arr[start:end]
        self.labels = self.labels[start:end]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.images[idx])
        label = int(self.labels[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def cifar10_base(cfg: dict, train: bool) -> datasets.CIFAR10:
    return datasets.CIFAR10(root=cfg["dataset"]["data_root"], train=train, download=True)


def train_preaugment():
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
        ]
    )
