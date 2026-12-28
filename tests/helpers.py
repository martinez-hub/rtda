"""Small models, datasets and configs shared by the tests."""

from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from torch import nn

CONFIG_DIR = Path(__file__).resolve().parents[1] / "experiments" / "configs"


class TinyNet(nn.Module):
    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(2),
            nn.Flatten(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def write_image_folder(
    root: Path, classes=("a", "b", "c"), per_class: int = 2, size: int = 40, splits=("train", "test")
):
    rng = np.random.default_rng(0)
    for split in splits:
        for name in classes:
            folder = root / split / name
            folder.mkdir(parents=True)
            for i in range(per_class):
                # Grayscale, like the medical images.
                arr = rng.integers(60, 180, (size, size), dtype=np.uint8)
                Image.fromarray(arr).save(folder / f"{i}.png")


def medical_config(root: Path, method: str, shifts=None) -> dict:
    """The shipped POCUS config, shrunk to run on a tiny dataset."""
    cfg = yaml.safe_load((CONFIG_DIR / "pocus.yaml").read_text(encoding="utf-8"))
    cfg["dataset"].update(data_root=str(root), image_size=[32, 32])
    cfg["train"].update(method=method, batch_size=6)
    cfg["attack"]["num_steps"] = 2
    cfg["eval"]["adversarial_attack"].update(epsilons=[0.3], num_steps=2)
    cfg["system"].update(num_workers=0, device="cpu")
    if shifts is not None:
        cfg["augment"]["contrast_shifts"] = shifts
    return cfg
