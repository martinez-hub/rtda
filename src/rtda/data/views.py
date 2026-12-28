"""Augmented views of a clean image, and the dataset that yields them."""

from __future__ import annotations

from functools import partial

from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from rtda.augmentations.augmix import AugMix


def shift_contrast(image: Image.Image, _severity=None, *, factor: float) -> Image.Image:
    """The paper's natural variation: scale contrast about the image mean."""
    return ImageEnhance.Contrast(image).enhance(factor)


class ContrastShift:
    """Apply one contrast shift, then preprocess."""

    def __init__(self, factor: float, preprocess) -> None:
        self.factor = factor
        self.preprocess = preprocess

    def __call__(self, image: Image.Image):
        return self.preprocess(shift_contrast(image, factor=self.factor))


def build_view_fns(cfg: dict, preprocess) -> list:
    """Return the augmentation functions g_aug that cfg's training method needs."""
    method = cfg["train"]["method"]
    augment = cfg["augment"]
    if method in {"vanilla", "adversarial", "advl"}:
        return []

    factors = [float(f) for f in (augment.get("contrast_shifts") or {}).values()]
    if method == "dataaug":  # Eq. 5: the contrast shift itself, without AugMix.
        return [ContrastShift(factor, preprocess) for factor in factors]

    augmix = partial(
        AugMix,
        severity=augment["severity"],
        width=augment["augmix_width"],
        depth=augment["augmix_depth"],
        alpha=augment["alpha"],
        all_ops=bool(augment.get("all_ops", False)),
        preprocess=preprocess,
    )
    if augment.get("augmix_ops", "standard") == "contrast":
        # AugMix chains and mixing, with a contrast shift as the only operation. Each
        # shift gets its own view (Section 5.3).
        views = [augmix(operations=[partial(shift_contrast, factor=f)]) for f in factors]
    else:
        views = [augmix()]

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
