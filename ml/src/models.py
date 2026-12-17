"""Model architectures for WasteClassifierAI: BaselineCNN and MobileNetV3."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class BaselineCNN(nn.Module):
    """Lightweight 4-block convolutional neural network baseline for 224x224 waste images."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 4: 28 -> 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def _disable_inplace_activations(module: nn.Module) -> None:
    """Disable inplace activations so Grad-CAM hooks never hit autograd inplace errors."""
    for child in module.modules():
        if hasattr(child, "inplace"):
            child.inplace = False


def build_model(
    architecture: str,
    num_classes: int = 6,
    pretrained: bool = True,
) -> tuple[nn.Module, bool]:
    """Build the requested model architecture and return (model, used_pretrained_weights)."""
    arch = architecture.lower()
    if arch == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes), False

    if arch == "mobilenet_v3_large":
        used_pretrained = False
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        try:
            model = models.mobilenet_v3_large(weights=weights)
            used_pretrained = weights is not None
        except Exception:
            model = models.mobilenet_v3_large(weights=None)
            used_pretrained = False

        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        _disable_inplace_activations(model)
        return model, used_pretrained

    if arch == "mobilenet_v3_small":
        used_pretrained = False
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        try:
            model = models.mobilenet_v3_small(weights=weights)
            used_pretrained = weights is not None
        except Exception:
            model = models.mobilenet_v3_small(weights=None)
            used_pretrained = False

        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        _disable_inplace_activations(model)
        return model, used_pretrained

    raise ValueError(f"Unsupported architecture: {architecture}")


def get_gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the final spatial convolutional layer for Grad-CAM."""
    arch = architecture.lower()
    if arch == "baseline_cnn":
        # Last Conv2d + BatchNorm + ReLU output in features
        return model.features[14]
    if arch in ("mobilenet_v3_large", "mobilenet_v3_small"):
        return model.features[-1]
    raise ValueError(f"No Grad-CAM target layer configured for: {architecture}")
