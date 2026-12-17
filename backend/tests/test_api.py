"""Automated backend API & real model inference tests for WasteClassifierAI."""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Use an isolated test SQLite DB so production/dev DB is untouched
TEST_DB_PATH = ROOT_DIR / "backend" / "tests" / "test_waste_classifier.db"
os.environ["WASTE_DB_PATH"] = str(TEST_DB_PATH)

from backend.app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    with TestClient(app) as test_client:
        yield test_client
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()


def _make_sample_image_bytes(fmt: str = "JPEG", color: tuple[int, int, int] = (34, 139, 34)) -> bytes:
    img = Image.new("RGB", (256, 256), color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["database_ready"] is True
    assert data["selected_architecture"] in {"baseline_cnn", "mobilenet_v3_large"}


def test_model_info_endpoint(client: TestClient) -> None:
    res = client.get("/api/v1/model-info")
    assert res.status_code == 200
    data = res.json()
    assert data["num_classes"] == 6
    assert data["classes"] == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    assert data["preprocessing"]["image_size"] == 224
    assert "selected_model_test_metrics" in data["evaluation_summary"]


def test_classes_endpoint(client: TestClient) -> None:
    res = client.get("/api/v1/classes")
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 6
    names = [c["category"] for c in data["classes"]]
    assert names == ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


@pytest.mark.parametrize("fmt,filename,mime", [
    ("JPEG", "bottle.jpg", "image/jpeg"),
    ("PNG", "can.png", "image/png"),
    ("WEBP", "box.webp", "image/webp"),
])
def test_valid_image_prediction_and_history_lifecycle(
    client: TestClient, fmt: str, filename: str, mime: str
) -> None:
    img_bytes = _make_sample_image_bytes(fmt=fmt)
    res = client.post(
        "/api/v1/predict",
        files={"file": (filename, img_bytes, mime)},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["predicted_category"] in {"cardboard", "glass", "metal", "paper", "plastic", "trash"}
    assert 0.0 <= payload["confidence"] <= 100.0
    assert len(payload["top_three"]) == 3
    assert payload["gradcam_available"] is True
    assert payload["gradcam_image"].startswith("data:image/png;base64,")
    assert "disposal_guidance" in payload

    pred_id = payload["prediction_id"]

    # Verify item appears in history
    hist_res = client.get("/api/v1/history")
    assert hist_res.status_code == 200
    hist_data = hist_res.json()
    ids = [item["id"] for item in hist_data["items"]]
    assert pred_id in ids

    # Verify deletion
    del_res = client.delete(f"/api/v1/history/{pred_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    # Deleting again returns 404
    del_again = client.delete(f"/api/v1/history/{pred_id}")
    assert del_again.status_code == 404


def test_real_dataset_image_prediction(client: TestClient) -> None:
    """Verify prediction on an actual TrashNet test image if present."""
    splits_path = ROOT_DIR / "ml" / "datasets" / "splits.csv"
    if not splits_path.exists():
        pytest.skip("Dataset splits not present.")
    import pandas as pd

    df = pd.read_csv(splits_path)
    test_row = df[df["split"] == "test"].iloc[0]
    img_path = ROOT_DIR / str(test_row["filepath"])
    with open(img_path, "rb") as f:
        res = client.post(
            "/api/v1/predict",
            files={"file": (img_path.name, f.read(), "image/jpeg")},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_category"] in {"cardboard", "glass", "metal", "paper", "plastic", "trash"}
    assert data["gradcam_available"] is True
    client.delete(f"/api/v1/history/{data['prediction_id']}")


def test_invalid_file_type_rejected(client: TestClient) -> None:
    res = client.post(
        "/api/v1/predict",
        files={"file": ("notes.txt", b"not an image at all", "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported" in res.json()["detail"]


def test_corrupted_image_rejected(client: TestClient) -> None:
    res = client.post(
        "/api/v1/predict",
        files={"file": ("broken.jpg", b"\xff\xd8\xff\xe0CORRUPTED_BYTES", "image/jpeg")},
    )
    assert res.status_code == 400
    assert "Corrupted" in res.json()["detail"] or "Unsupported" in res.json()["detail"]


def test_empty_file_rejected(client: TestClient) -> None:
    res = client.post(
        "/api/v1/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()
