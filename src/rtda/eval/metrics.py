from __future__ import annotations

import torch
import torch.nn.functional as F


def brier_scores(probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Per-sample Brier score; lower is better.

    With two classes this is the paper's Eq. 12, (p - y)^2 for the positive class. That
    equation is binary only, so with more classes the squared errors are summed over
    classes (Brier's original multi-class definition).
    """
    if probs.size(1) == 2:
        return (probs[:, 1] - labels.to(probs.dtype)) ** 2
    onehot = F.one_hot(labels, probs.size(1)).to(probs.dtype)
    return ((probs - onehot) ** 2).sum(dim=1)
