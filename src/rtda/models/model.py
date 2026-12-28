from __future__ import annotations

import torch.nn as nn
from torchvision.models import resnet18, resnet50, wide_resnet50_2

_BUILDERS = {"wrn50_2": wide_resnet50_2, "resnet18": resnet18, "resnet50": resnet50}


class ResNetClassifier(nn.Module):
    """Randomly initialized torchvision ResNet.

    stem "cifar" swaps the 7x7 stride-2 convolution and max-pool for a 3x3 stride-1
    convolution, for 32x32 inputs. stem "imagenet" keeps the standard network.
    """

    def __init__(self, name: str, num_classes: int, stem: str) -> None:
        super().__init__()
        self.net = _BUILDERS[name](weights=None, num_classes=num_classes)
        if stem == "cifar":
            self.net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.net.maxpool = nn.Identity()

    def forward(self, x):
        return self.net(x)


def build_model(cfg: dict) -> nn.Module:
    model_cfg = cfg.get("model", {})
    name = model_cfg.get("name", "wrn50_2")
    if name not in _BUILDERS:
        raise ValueError(f"Unsupported model.name: {name}")
    return ResNetClassifier(
        name=name,
        num_classes=int(model_cfg.get("num_classes", 10)),
        stem=model_cfg.get("stem", "cifar"),
    )
