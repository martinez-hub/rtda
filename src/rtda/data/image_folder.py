"""Image-folder datasets, used for the paper's medical imaging tasks.

Expected layout: <root>/{train,test}/<class name>/<image files>, and optionally <root>/val.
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


def has_val_folder(cfg: dict) -> bool:
    return (Path(cfg["dataset"]["data_root"]) / "val").is_dir()


def image_folder_base(cfg: dict, split: str) -> datasets.ImageFolder:
    root = Path(cfg["dataset"]["data_root"])
    height, width = cfg["dataset"]["image_size"]
    resize = transforms.Resize((int(height), int(width)))

    folders = {}
    for name in ("train", "test", *(["val"] if has_val_folder(cfg) else [])):
        if not (root / name).is_dir():
            raise FileNotFoundError(
                f"Missing {root / name}. Expected <data_root>/{{train,test}}/<class>/<images>."
            )
        folders[name] = datasets.ImageFolder(str(root / name), transform=resize)

    classes = folders["train"].classes
    for name, folder in folders.items():
        if folder.classes != classes:
            raise ValueError(
                f"train and {name} classes differ under {root}: {classes} vs {folder.classes}"
            )
    num_classes = int(cfg["model"]["num_classes"])
    if len(classes) != num_classes:
        raise ValueError(f"model.num_classes is {num_classes} but {root} has classes {classes}")
    return folders[split]
