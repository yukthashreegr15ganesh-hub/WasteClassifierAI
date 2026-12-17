"""Configuration settings for the WasteClassifierAI FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
MODELS_DIR = Path(os.getenv("WASTE_MODELS_DIR", str(BACKEND_DIR / "models")))
DB_PATH = Path(os.getenv("WASTE_DB_PATH", str(BACKEND_DIR / "database" / "waste_classifier.db")))

MAX_UPLOAD_SIZE_BYTES = int(os.getenv("WASTE_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))  # 10 MB
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

_env_origins = os.getenv("WASTE_CORS_ORIGINS", "")
CORS_ORIGINS = (
    [o.strip() for o in _env_origins.split(",") if o.strip()]
    if _env_origins
    else DEFAULT_CORS_ORIGINS
)
CORS_ORIGIN_REGEX = os.getenv("WASTE_CORS_ORIGIN_REGEX") or None

_torch_threads_raw = os.getenv("WASTE_TORCH_THREADS", "").strip()
TORCH_NUM_THREADS = int(_torch_threads_raw) if _torch_threads_raw else None
