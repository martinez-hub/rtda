"""Augmented views of a clean image, and the dataset that yields them."""

from __future__ import annotations

from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from rtda.augmentations.augmix import AugMix


class ContrastShift:
    """The paper's natural variation: scale contrast about the image mean."""

    def __init__(self, factor: float, preprocess) -> None:
        self.factor = factor
        self.preprocess = preprocess

    def __call__(self, image: Image.Image):
        return self.preprocess(ImageEnhance.Contrast(image).enhance(self.factor))


def build_view_fns(cfg: dict, preprocess) -> list:
    """Return the augmentation functions g_aug that cfg's training method needs."""
    method = cfg["train"]["method"]
    augment = cfg["augment"]
    if method in {"vanilla", "adversarial", "advl"}:
        return []

    # DataAug is defined by the contrast shift (Eq. 5), whatever augment.view says.
    if method == "dataaug" or augment.get("view", "augmix") == "contrast":
        views = [ContrastShift(float(f), preprocess) for f in augment["contrast_shifts"].values()]
    else:
        views = [
            AugMix(
                severity=augment["severity"],
                width=augment["augmix_width"],
                depth=augment["augmix_depth"],
                alpha=augment["alpha"],
                all_ops=bool(augment.get("all_ops", False)),
                preprocess=preprocess,
            )
        ]

    # AugMix compares the clean image with two augmented samples (Eq. 6).
    if method == "augmix" and len(views) == 1:
        views = views * 2
    return views


class MultiViewDataset(Dataset):
    """Yield (clean, *views, label) from a dataset of (PIL image, label) pairs."""

    def __init__(self, base, preprocess, view_fns=(), preaugment=None) -> None:
        self.base = base
        self.preprocess = preprocess
        self.view_fns = list(view_fns)
        self.preaugment = preaugment

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        image, label = self.base[idx]
        if self.preaugment is not None:
            image = self.preaugment(image)
        clean = self.preprocess(image)
        return (clean, *(view(image) for view in self.view_fns), int(label))
