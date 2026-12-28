from __future__ import annotations

import torch
import torch.nn.functional as F

from rtda.utils.config import CIFAR10_MEAN, CIFAR10_STD


def _channel_tensor(values, x: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(values, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)


def _project_l2(delta: torch.Tensor, eps: float) -> torch.Tensor:
    flat = delta.view(delta.size(0), -1)
    norm = torch.norm(flat, p=2, dim=1, keepdim=True).clamp_min(1e-12)
    factor = torch.clamp(eps / norm, max=1.0)
    projected = flat * factor
    return projected.view_as(delta)


def pgd_l2_attack(
    model,
    x_norm: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    step_size: float,
    num_steps: int,
    random_start: bool = True,
    mean=CIFAR10_MEAN,
    std=CIFAR10_STD,
) -> torch.Tensor:
    """L2-PGD in [0, 1] pixel space; x_norm and the result are normalized with mean/std."""
    mean = _channel_tensor(mean, x_norm)
    std = _channel_tensor(std, x_norm)
    x = (x_norm * std + mean).detach()

    if random_start:
        delta = torch.randn_like(x)
        delta = _project_l2(delta, epsilon)
    else:
        delta = torch.zeros_like(x)

    adv = (x + delta).clamp(0.0, 1.0)

    for _ in range(num_steps):
        adv = adv.detach().requires_grad_(True)
        logits = model((adv - mean) / std)
        loss = F.cross_entropy(logits, labels)

        grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]
        grad_norm = grad.view(grad.size(0), -1).norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
        grad_unit = grad / grad_norm.view(-1, 1, 1, 1)

        adv = adv + step_size * grad_unit
        delta = _project_l2(adv - x, epsilon)
        adv = (x + delta).clamp(0.0, 1.0)

    return (adv.detach() - mean) / std
