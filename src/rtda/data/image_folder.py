"""Image-folder datasets, used for the paper's medical imaging tasks.

Expected layout: <root>/{train,test}/<class name>/<image files>.
"""

from __future__ import annotations

from pathlib import Path

from torchvision import datasets, transforms


def geometric_preaugment(cfg: dict):
    """Random rotation and shear for training images, or None when both are off."""
    rotate = float(cfg["augment"].get("rotate_degrees", 0))
    shear = float(cfg["augment"].get("shear_degrees", 0))
    if rotate == 0 and shear == 0:
        return None
    return transforms.RandomAffine(
        degrees=rotate,
        shear=(-shear, shear, -shear, shear),
        interpolation=transforms.InterpolationMode.BILINEAR,
    )


def image_folder_base(cfg: dict, train: bool) -> datasets.ImageFolder:
    root = Path(cfg["dataset"]["data_root"])
    height, width = cfg["dataset"]["image_size"]
    resize = transforms.Resize((int(height), int(width)))

    splits = {}
    for split in ("train", "test"):
        if not (root / split).is_dir():
            raise FileNotFoundError(
                f"Missing {root / split}. Expected <data_root>/{{train,test}}/<class>/<images>."
            )
        splits[split] = datasets.ImageFolder(str(root / split), transform=resize)

    if splits["train"].classes != splits["test"].classes:
        raise ValueError(
            f"train and test classes differ under {root}: "
            f"{splits['train'].classes} vs {splits['test'].classes}"
        )
    num_classes = int(cfg["model"]["num_classes"])
    if len(splits["train"].classes) != num_classes:
        raise ValueError(
            f"model.num_classes is {num_classes} but {root} has classes {splits['train'].classes}"
        )
    return splits["train" if train else "test"]
