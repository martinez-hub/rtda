from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tqdm import tqdm

from rtda.attacks.pgd import pgd_l2_attack
from rtda.training.losses import jsd_consistency_loss
from rtda.utils.config import ADVERSARIAL_METHODS, get_normalization


@dataclass
class TrainMetrics:
    train_loss: float
    train_acc: float


def _acc(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == labels).float().mean().item()


def _adversarial_examples(model, clean: torch.Tensor, labels: torch.Tensor, cfg: dict):
    attack_cfg = cfg["attack"]
    scale = float(attack_cfg.get("pixel_scale", 255.0))
    mean, std = get_normalization(cfg)

    was_training = model.training
    model.eval()
    adv = pgd_l2_attack(
        model=model,
        x_norm=clean,
        labels=labels,
        epsilon=float(attack_cfg["epsilon"]) / scale,
        step_size=float(attack_cfg["step_size"]) / scale,
        num_steps=int(attack_cfg["num_steps"]),
        random_start=bool(attack_cfg.get("random_start", True)),
        mean=mean,
        std=std,
    )
    model.train(was_training)
    return adv


def compute_loss(model, clean, views, labels, cfg):
    """Return (loss, logits used for the training accuracy).

    Equation numbers refer to the RTDA paper (arXiv 2506.17133).
    """
    train_cfg = cfg["train"]
    method = train_cfg["method"]
    adv = _adversarial_examples(model, clean, labels, cfg) if method in ADVERSARIAL_METHODS else None

    if method == "adversarial":  # Eq. 2
        logits_adv = model(adv)
        return F.cross_entropy(logits_adv, labels), logits_adv

    logits_clean = model(clean)
    if method == "vanilla":  # Eq. 1
        return F.cross_entropy(logits_clean, labels), logits_clean

    if method == "advl":  # Eq. 3
        weight = float(train_cfg.get("advl_weight", 1.0))
        loss = F.cross_entropy(logits_clean, labels) + weight * F.cross_entropy(model(adv), labels)
        return loss, logits_clean

    logits_views = [model(view) for view in views]
    if method == "dataaug":  # Eq. 5, averaged over the shifts when there are several
        weight = float(train_cfg.get("dataaug_weight", 1.0))
        ce_views = sum(F.cross_entropy(x, labels) for x in logits_views) / len(logits_views)
        return F.cross_entropy(logits_clean, labels) + weight * ce_views, logits_clean

    jsd_weight = float(train_cfg.get("jsd_weight", 12.0))
    if method == "augmix":  # Eq. 6
        ce = F.cross_entropy(logits_clean, labels)
        jsd = jsd_consistency_loss(logits_clean, *logits_views)
    elif method in {"robustaugmix", "rtda"}:  # Eq. 9 and Eq. 10
        logits_adv = model(adv)
        ce = F.cross_entropy(logits_adv if method == "rtda" else logits_clean, labels)
        jsd = jsd_consistency_loss(logits_clean, *logits_views, logits_adv)
    else:
        raise ValueError(f"Unknown train.method: {method}")
    return ce + jsd_weight * jsd, logits_clean


def train_one_epoch(model, loader, optimizer, device, cfg) -> TrainMetrics:
    model.train()
    max_steps = int(cfg["train"].get("max_steps", 0))

    total_loss = 0.0
    total_acc = 0.0
    n = 0

    for step_idx, batch in enumerate(tqdm(loader, desc="train", leave=False), start=1):
        if max_steps > 0 and step_idx > max_steps:
            break

        optimizer.zero_grad(set_to_none=True)
        clean, *views, labels = [x.to(device) for x in batch]
        loss, logits = compute_loss(model, clean, views, labels, cfg)
        loss.backward()
        optimizer.step()

        b = labels.size(0)
        total_loss += loss.item() * b
        total_acc += _acc(logits, labels) * b
        n += b

    return TrainMetrics(train_loss=total_loss / max(n, 1), train_acc=total_acc / max(n, 1))
