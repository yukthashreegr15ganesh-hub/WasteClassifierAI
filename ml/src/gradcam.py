"""Grad-CAM visual explanation utility for PyTorch CNN and MobileNetV3 models."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Compute Grad-CAM saliency heatmaps and RGB image overlays."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._hook_handle = self.target_layer.register_forward_hook(self._on_forward)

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
        """Detach forward hook."""
        self._hook_handle.remove()

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, torch.Tensor]:
        """Compute normalized 2D Grad-CAM heatmap in [0, 1] and return (heatmap, class_idx, logits)."""
        self.activations = None
        self.gradients = None
        self.model.eval()

        tensor = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(tensor)

        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        self.model.zero_grad(set_to_none=True)
        score = logits[0, class_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global average pooling over spatial gradients: (C,)
        weights = torch.mean(self.gradients[0], dim=(1, 2))
        activations = self.activations[0]

        cam = torch.zeros(activations.shape[1:], dtype=activations.dtype, device=activations.device)
        for idx, weight in enumerate(weights):
            cam = cam + weight * activations[idx]

        cam = F.relu(cam)
        cam_np = cam.detach().cpu().numpy()
        max_val = float(np.max(cam_np))
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        else:
            cam_np = np.zeros_like(cam_np)

        height, width = input_tensor.shape[2], input_tensor.shape[3]
        cam_resized = cv2.resize(cam_np, (width, height), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        return cam_resized, class_idx, logits.detach()


def create_gradcam_overlay_base64(
    original_rgb: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> str:
    """Blend a [0,1] Grad-CAM heatmap onto the resized RGB image and encode as base64 PNG."""
    h, w = heatmap.shape
    resized = original_rgb.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    img_np = np.asarray(resized, dtype=np.float32)

    heatmap_uint8 = np.uint8(255 * np.clip(heatmap, 0.0, 1.0))
    # cv2.applyColorMap returns BGR; convert to RGB
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    blended = (1.0 - alpha) * img_np + alpha * colored_rgb
    blended_uint8 = np.uint8(np.clip(blended, 0, 255))

    out_img = Image.fromarray(blended_uint8)
    buf = io.BytesIO()
    out_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
