"""Model factory for classifier architectures."""

from __future__ import annotations

import torch.nn as nn

from src.models.proxy_cnn import ProxyCNN
from src.models.resnet import ResNet18


def build_model(arch: str, num_classes: int, input_size: int = 32) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        return ResNet18(num_classes=num_classes, input_size=input_size)
    if arch == "proxy_cnn":
        return ProxyCNN(num_classes=num_classes, input_size=input_size)
    raise ValueError(f"Unsupported architecture: {arch}")
