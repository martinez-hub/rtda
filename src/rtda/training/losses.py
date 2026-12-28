from __future__ import annotations

import torch
import torch.nn.functional as F


def jsd_consistency_loss(*logits: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence between the predictions for two or more views."""
    probs = [F.softmax(x, dim=1) for x in logits]
    log_mixture = torch.log(torch.clamp(sum(probs) / len(probs), 1e-7, 1.0))
    return sum(F.kl_div(log_mixture, p, reduction="batchmean") for p in probs) / len(probs)
