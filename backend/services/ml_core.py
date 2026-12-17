"""Self-contained PyTorch model architectures, transforms, and Grad-CAM for backend inference."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


class BaselineCNN(nn.Module):
    """4-block CNN architecture matching the ML training pipeline."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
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


def _disable_inplace(module: nn.Module) -> None:
    for child in module.modules():
        if hasattr(child, "inplace"):
            child.inplace = False


def build_inference_model(architecture: str, num_classes: int) -> nn.Module:
    """Instantiate the architecture without downloading remote weights."""
    arch = architecture.lower()
    if arch == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        _disable_inplace(model)
        return model
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        _disable_inplace(model)
        return model
    raise ValueError(f"Unsupported architecture: {architecture}")


def get_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the final spatial convolutional layer for Grad-CAM."""
    arch = architecture.lower()
    if arch == "baseline_cnn":
        return model.features[14]
    if arch in ("mobilenet_v3_large", "mobilenet_v3_small"):
        return model.features[-1]
    raise ValueError(f"Unsupported Grad-CAM architecture: {architecture}")


def build_preprocess_transform(preprocessing_cfg: dict) -> transforms.Compose:
    """Build deterministic preprocessing transform from saved preprocessing_config.json."""
    size = int(preprocessing_cfg.get("image_size", 224))
    mean = preprocessing_cfg.get("normalization_mean", [0.485, 0.456, 0.406])
    std = preprocessing_cfg.get("normalization_std", [0.229, 0.224, 0.225])
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class GradCAMExplainer:
    """Generate Grad-CAM heatmaps and PNG base64 overlays for inference."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._on_backward)

    def _on_backward(self, grad: torch.Tensor) -> None:
        self.gradients = grad

    def remove(self) -> None:
        self._handle.remove()

    def explain(
        self,
        input_tensor: torch.Tensor,
        original_rgb: Image.Image,
    ) -> tuple[torch.Tensor, str]:
        """Run forward + backward pass for the predicted class and return (logits, data_url)."""
        self.activations = None
        self.gradients = None
        self.model.eval()

        tensor = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(tensor)
        pred_idx = int(torch.argmax(logits, dim=1).item())

        self.model.zero_grad(set_to_none=True)
        logits[0, pred_idx].backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM failed to capture activations/gradients.")

        weights = torch.mean(self.gradients[0], dim=(1, 2))
        acts = self.activations[0]
        cam = torch.zeros(acts.shape[1:], dtype=acts.dtype, device=acts.device)
        for idx, weight in enumerate(weights):
            cam = cam + weight * acts[idx]

        cam = F.relu(cam)
        cam_np = cam.detach().cpu().numpy()
        max_val = float(np.max(cam_np))
        cam_np = cam_np / max_val if max_val > 1e-8 else np.zeros_like(cam_np)

        h, w = input_tensor.shape[2], input_tensor.shape[3]
        heatmap = np.clip(cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)

        resized = original_rgb.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
        img_np = np.asarray(resized, dtype=np.float32)
        colored_bgr = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        blended = np.uint8(np.clip(0.55 * img_np + 0.45 * colored_rgb, 0, 255))

        buf = io.BytesIO()
        Image.fromarray(blended).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return logits.detach(), f"data:image/png;base64,{b64}"
