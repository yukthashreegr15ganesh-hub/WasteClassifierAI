"""Inference service for loading the trained PyTorch model and classifying waste images."""

from __future__ import annotations

import hashlib
import io
import json
import re
import threading
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_IMAGE_FORMATS,
    ALLOWED_MIME_TYPES,
    MAX_UPLOAD_SIZE_BYTES,
    MODELS_DIR,
    TORCH_NUM_THREADS,
)
from backend.services.ml_core import (
    GradCAMExplainer,
    build_inference_model,
    build_preprocess_transform,
    get_target_layer,
)
from backend.services.waste_guidance import get_guidance_for_category


class InvalidImageError(ValueError):
    """Raised when an uploaded image fails format, size, or integrity validation."""


def _sanitize_filename(filename: str | None) -> str:
    """Keep only a safe basename without directory components."""
    raw = Path(filename or "upload.jpg").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw)
    return cleaned[:100] or "upload.jpg"


class WasteClassifierService:
    """Loads saved model artifacts and executes real PyTorch predictions + Grad-CAM."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: torch.nn.Module | None = None
        self.classes: list[str] = []
        self.model_config: dict = {}
        self.preprocessing_config: dict = {}
        self.evaluation_metrics: dict = {}
        self.transform = None
        self.loaded: bool = False
        self._lock = threading.Lock()

    def load(self) -> None:
        """Load trained weights, class mapping, and configs from disk."""
        if TORCH_NUM_THREADS is not None and TORCH_NUM_THREADS > 0:
            torch.set_num_threads(TORCH_NUM_THREADS)
        weights_path = self.models_dir / "waste_classifier.pt"
        mapping_path = self.models_dir / "class_mapping.json"
        config_path = self.models_dir / "model_config.json"
        preproc_path = self.models_dir / "preprocessing_config.json"
        metrics_path = self.models_dir / "evaluation_metrics.json"

        for p in (weights_path, mapping_path, config_path, preproc_path, metrics_path):
            if not p.exists():
                raise FileNotFoundError(f"Required model artifact missing: {p}")

        with open(mapping_path, "r", encoding="utf-8") as f:
            class_mapping = json.load(f)
        with open(config_path, "r", encoding="utf-8") as f:
            self.model_config = json.load(f)
        with open(preproc_path, "r", encoding="utf-8") as f:
            self.preprocessing_config = json.load(f)
        with open(metrics_path, "r", encoding="utf-8") as f:
            self.evaluation_metrics = json.load(f)

        self.classes = list(class_mapping["classes"])
        arch = self.model_config["selected_architecture"]
        ckpt = torch.load(weights_path, map_location=self.device)

        model = build_inference_model(arch, num_classes=len(self.classes))
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(self.device)
        model.eval()

        self.model = model
        self.transform = build_preprocess_transform(self.preprocessing_config)
        self.loaded = True

    def validate_and_decode_image(
        self,
        raw_bytes: bytes,
        filename: str | None,
        content_type: str | None,
    ) -> tuple[Image.Image, dict]:
        """Validate upload size, file extension/MIME, image format, and pixel integrity."""
        if not raw_bytes:
            raise InvalidImageError("Uploaded file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_SIZE_BYTES:
            max_mb = MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
            raise InvalidImageError(f"File exceeds maximum allowed size of {max_mb:.1f} MB.")

        safe_name = _sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise InvalidImageError(
                f"Unsupported file extension '{ext}'. Allowed formats: JPEG, PNG, WEBP."
            )

        if content_type:
            normalized_ct = content_type.split(";")[0].strip().lower()
            if normalized_ct not in ALLOWED_MIME_TYPES and normalized_ct != "application/octet-stream":
                raise InvalidImageError(
                    f"Unsupported content type '{normalized_ct}'. Allowed types: JPEG, PNG, WEBP."
                )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img_format = (img.format or "").upper()
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
            raise InvalidImageError(f"Corrupted or unreadable image file: {exc}") from exc

        if img_format not in ALLOWED_IMAGE_FORMATS:
            raise InvalidImageError(
                f"Unsupported image format '{img_format or 'unknown'}'. Allowed formats: JPEG, PNG, WEBP."
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                oriented = ImageOps.exif_transpose(img)
                width, height = oriented.size
                if width <= 0 or height <= 0:
                    raise InvalidImageError("Image has invalid dimensions.")
                rgb_image = oriented.convert("RGB")
                rgb_image.load()
        except InvalidImageError:
            raise
        except Exception as exc:
            raise InvalidImageError(f"Failed to decode RGB image pixels: {exc}") from exc

        metadata = {
            "filename": safe_name,
            "format": img_format,
            "width": int(width),
            "height": int(height),
            "size_bytes": len(raw_bytes),
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }
        return rgb_image, metadata

    def predict(
        self,
        raw_bytes: bytes,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> dict:
        """Run end-to-end validation, preprocessing, PyTorch inference, and Grad-CAM."""
        if not self.loaded or self.model is None or self.transform is None:
            raise RuntimeError("Classifier model is not loaded.")

        rgb_image, metadata = self.validate_and_decode_image(raw_bytes, filename, content_type)
        input_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        arch = self.model_config["selected_architecture"]

        gradcam_image: str | None = None
        gradcam_available = False
        gradcam_explanation = (
            "Grad-CAM highlights the image regions that contributed most strongly "
            "to the predicted waste category."
        )

        # Lock around model + hooks for thread-safe concurrent API requests
        with self._lock:
            try:
                target_layer = get_target_layer(self.model, arch)
                explainer = GradCAMExplainer(self.model, target_layer)
                try:
                    logits, gradcam_image = explainer.explain(input_tensor, rgb_image)
                    gradcam_available = True
                finally:
                    explainer.remove()
            except Exception as exc:
                gradcam_available = False
                gradcam_image = None
                gradcam_explanation = f"Grad-CAM unavailable for this input ({exc}); standard inference completed."
                with torch.no_grad():
                    logits = self.model(input_tensor)

        probs = torch.softmax(logits[0], dim=0).cpu().tolist()
        scored = [
            {
                "category": self.classes[i],
                "probability": round(float(probs[i]), 6),
                "confidence": round(float(probs[i]) * 100.0, 2),
            }
            for i in range(len(self.classes))
        ]
        scored.sort(key=lambda item: item["probability"], reverse=True)

        top_pred = scored[0]
        top_three = scored[:3]
        guidance = get_guidance_for_category(top_pred["category"])

        return {
            "predicted_category": top_pred["category"],
            "confidence": top_pred["confidence"],
            "top_three": top_three,
            "gradcam_available": gradcam_available,
            "gradcam_image": gradcam_image,
            "gradcam_explanation": gradcam_explanation,
            "disposal_guidance": guidance,
            "image_metadata": metadata,
        }

    def get_model_info(self) -> dict:
        """Return model architecture, preprocessing, and real evaluation summary."""
        if not self.loaded:
            raise RuntimeError("Classifier model is not loaded.")

        arch = self.model_config["selected_architecture"]
        models_eval = self.evaluation_metrics.get("models", {})
        selected_eval = models_eval.get(arch, {})
        comparison = {
            name: {
                "test_accuracy": info.get("test_metrics", {}).get("test_accuracy"),
                "macro_f1": info.get("test_metrics", {}).get("macro_f1"),
                "macro_precision": info.get("test_metrics", {}).get("macro_precision"),
                "macro_recall": info.get("test_metrics", {}).get("macro_recall"),
                "best_epoch": info.get("best_epoch"),
                "epochs": info.get("epochs"),
                "total_parameters": info.get("total_parameters"),
            }
            for name, info in models_eval.items()
        }
        return {
            "model_name": self.model_config.get("model_name", "WasteClassifierAI"),
            "selected_architecture": arch,
            "num_classes": len(self.classes),
            "classes": self.classes,
            "used_pretrained_weights": bool(self.model_config.get("used_pretrained_weights", False)),
            "total_parameters": int(self.model_config.get("total_parameters", 0)),
            "gradcam_supported": bool(self.model_config.get("gradcam_supported", True)),
            "gradcam_target_layer": self.model_config.get("gradcam_target_layer", ""),
            "device": str(self.device),
            "preprocessing": self.preprocessing_config,
            "evaluation_summary": {
                "selected_model_test_metrics": selected_eval.get("test_metrics", {}),
                "model_comparison": comparison,
            },
        }
