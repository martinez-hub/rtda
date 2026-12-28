from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


METHODS = ("vanilla", "adversarial", "advl", "dataaug", "augmix", "robustaugmix", "rtda")
ADVERSARIAL_METHODS = frozenset({"adversarial", "advl", "robustaugmix", "rtda"})
MODEL_NAMES = ("wrn50_2", "resnet18", "resnet50")

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class ConfigError(ValueError):
    """Raised when config is invalid."""


def load_config(path: str | Path, method: str | None = None) -> dict[str, Any]:
    """Load and validate a config; method overrides train.method."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ConfigError("Config root must be a mapping")
    if method is not None:
        cfg.setdefault("train", {})["method"] = method
    validate_config(cfg)
    return cfg


def get_normalization(cfg: dict[str, Any]) -> tuple:
    """Return the (mean, std) used to normalize images, defaulting to CIFAR-10's."""
    dataset = cfg.get("dataset", {})
    return dataset.get("mean", CIFAR10_MEAN), dataset.get("std", CIFAR10_STD)


def validate_config(cfg: dict[str, Any]) -> None:
    required_roots = ["dataset", "train", "augment", "system", "output"]
    for key in required_roots:
        if key not in cfg:
            raise ConfigError(f"Missing root key: {key}")

    method = cfg["train"].get("method")
    if method not in METHODS:
        raise ConfigError(f"train.method must be one of: {', '.join(METHODS)}")

    _validate_dataset(cfg)
    _validate_views(cfg, method)

    severity = int(cfg["augment"].get("severity", 3))
    if severity < 1 or severity > 5:
        raise ConfigError("augment.severity must be in [1, 5]")

    batch_size = int(cfg["train"].get("batch_size", 0))
    if batch_size <= 0:
        raise ConfigError("train.batch_size must be positive")
    epochs = int(cfg["train"].get("epochs", 0))
    if epochs <= 0:
        raise ConfigError("train.epochs must be positive")

    max_steps = int(cfg["train"].get("max_steps", 0))
    if max_steps < 0:
        raise ConfigError("train.max_steps must be >= 0")
    scheduler = cfg["train"].get("scheduler", "cosine")
    if scheduler not in {"cosine", "step", "none"}:
        raise ConfigError("train.scheduler must be one of: cosine, step, none")
    if scheduler == "step":
        if int(cfg["train"].get("lr_step_epochs", 0)) <= 0:
            raise ConfigError("train.lr_step_epochs must be positive for the step scheduler")
        if float(cfg["train"].get("lr_gamma", 0)) <= 0:
            raise ConfigError("train.lr_gamma must be positive for the step scheduler")
    model_name = cfg.get("model", {}).get("name", "wrn50_2")
    if model_name not in MODEL_NAMES:
        raise ConfigError(f"model.name must be one of: {', '.join(MODEL_NAMES)}")
    if cfg.get("model", {}).get("stem", "cifar") not in {"cifar", "imagenet"}:
        raise ConfigError("model.stem must be one of: cifar, imagenet")
    prefetch_factor = int(cfg["system"].get("prefetch_factor", 2))
    if prefetch_factor <= 0:
        raise ConfigError("system.prefetch_factor must be positive")

    if method in ADVERSARIAL_METHODS:
        attack = cfg.get("attack")
        required = ("epsilon", "step_size", "num_steps")
        if not attack or any(key not in attack for key in required):
            raise ConfigError(f"train.method {method} needs attack.{{{','.join(required)}}}")
        values = [float(attack[key]) for key in required] + [float(attack.get("pixel_scale", 255.0))]
        if any(value <= 0 for value in values):
            raise ConfigError("attack.{epsilon,step_size,num_steps,pixel_scale} must be positive")

    eval_attack = cfg.get("eval", {}).get("adversarial_attack", {})
    if eval_attack:
        epsilons = eval_attack.get("epsilons", [1.0])
        if not isinstance(epsilons, list) or len(epsilons) == 0:
            raise ConfigError("eval.adversarial_attack.epsilons must be a non-empty list")
        if any(float(x) <= 0 for x in epsilons):
            raise ConfigError("eval.adversarial_attack.epsilons must all be positive")
        eval_steps = int(eval_attack.get("num_steps", 10))
        if eval_steps <= 0:
            raise ConfigError("eval.adversarial_attack.num_steps must be positive")
        eval_scale = float(eval_attack.get("pixel_scale", 1.0))
        if eval_scale <= 0:
            raise ConfigError("eval.adversarial_attack.pixel_scale must be positive")
        mode = eval_attack.get("step_size_mode", "proportional")
        if mode not in {"proportional", "fixed"}:
            raise ConfigError("eval.adversarial_attack.step_size_mode must be one of: proportional, fixed")
        if mode == "proportional":
            factor = float(eval_attack.get("step_size_factor", 2.5 / 7.0))
            if factor <= 0:
                raise ConfigError("eval.adversarial_attack.step_size_factor must be positive")
        else:
            step = float(eval_attack.get("step_size", 0.35714285714285715))
            if step <= 0:
                raise ConfigError("eval.adversarial_attack.step_size must be positive")


def _validate_dataset(cfg: dict[str, Any]) -> None:
    dataset = cfg["dataset"]
    name = dataset.get("name", "cifar10")
    if name not in {"cifar10", "image_folder"}:
        raise ConfigError("dataset.name must be one of: cifar10, image_folder")
    if not 0 <= float(dataset.get("val_fraction", 0)) < 1:
        raise ConfigError("dataset.val_fraction must be in [0, 1)")
    if name == "image_folder":
        for key in ("data_root", "image_size", "mean", "std"):
            if key not in dataset:
                raise ConfigError(f"dataset.{key} is required for image_folder datasets")
        if len(dataset["image_size"]) != 2:
            raise ConfigError("dataset.image_size must be [height, width]")
        if "num_classes" not in cfg.get("model", {}):
            raise ConfigError("model.num_classes is required for image_folder datasets")


def _validate_views(cfg: dict[str, Any], method: str) -> None:
    augment = cfg["augment"]
    augmix_ops = augment.get("augmix_ops", "standard")
    if augmix_ops not in {"standard", "contrast"}:
        raise ConfigError("augment.augmix_ops must be one of: standard, contrast")
    geometric = [float(augment.get(key, 0)) for key in ("rotate_degrees", "shear_degrees")]
    if any(not 0 <= degrees < 90 for degrees in geometric):
        raise ConfigError("augment.{rotate_degrees,shear_degrees} must be in [0, 90)")
    if any(geometric) and cfg["dataset"].get("name", "cifar10") != "image_folder":
        raise ConfigError("augment.{rotate_degrees,shear_degrees} need an image_folder dataset")
    shifts = augment.get("contrast_shifts") or {}
    if any(float(factor) <= 0 for factor in shifts.values()):
        raise ConfigError("augment.contrast_shifts factors must be positive")
    if (method == "dataaug" or augmix_ops == "contrast") and not shifts:
        raise ConfigError("dataaug and augmix_ops: contrast need augment.contrast_shifts")
