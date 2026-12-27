"""Lightweight fast ProxyCNN for PPO policy learning episodes."""

from __future__ import annotations

import torch
import torch.nn as nn


class ProxyCNN(nn.Module):
    """Compact 4-block ConvNet with BatchNorm & AdaptiveAvgPool for fast proxy episodes."""

    def __init__(self, num_classes: int = 10, input_size: int = 32):
        super().__init__()
        stride0 = 2 if input_size >= 64 else 1
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=stride0, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.feature_dim = 128
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.features(x)
        return torch.flatten(out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.fc(feats)
