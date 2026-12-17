"""FastAPI application entrypoint for WasteClassifierAI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import CORS_ORIGINS, CORS_ORIGIN_REGEX, MAX_UPLOAD_SIZE_BYTES
from backend.app.schemas import (
    ClassesResponse,
    DeleteHistoryResponse,
    HealthResponse,
    HistoryResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from backend.database.db import PredictionDatabase
from backend.services.classifier import InvalidImageError, WasteClassifierService
from backend.services.waste_guidance import get_all_guidance

classifier_service = WasteClassifierService()
db = PredictionDatabase()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite schema and load the trained PyTorch model on startup."""
    db.init_schema()
    classifier_service.load()
    yield


app = FastAPI(
    title="WasteClassifierAI API",
    description="Classify Waste. Enable Smarter Recycling. PyTorch + FastAPI inference service with Grad-CAM.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health, model readiness, and database status."""
    model_loaded = classifier_service.loaded
    db_ready = db.is_ready()
    arch = classifier_service.model_config.get("selected_architecture") if model_loaded else None
    overall = "healthy" if (model_loaded and db_ready) else "degraded"
    return HealthResponse(
        status=overall,
        model_loaded=model_loaded,
        database_ready=db_ready,
        selected_architecture=arch,
        device=str(classifier_service.device),
    )


@app.get("/api/v1/model-info", response_model=ModelInfoResponse, tags=["Model"])
def get_model_info() -> ModelInfoResponse:
    """Return loaded model metadata, preprocessing config, and test evaluation summary."""
    if not classifier_service.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts are not loaded.",
        )
    return ModelInfoResponse(**classifier_service.get_model_info())


@app.get("/api/v1/classes", response_model=ClassesResponse, tags=["Waste Guide"])
def get_classes() -> ClassesResponse:
    """Return supported waste categories and structured disposal guidance."""
    classes = classifier_service.classes or [
        "cardboard",
        "glass",
        "metal",
        "paper",
        "plastic",
        "trash",
    ]
    guidance_list = get_all_guidance(classes)
    return ClassesResponse(classes=guidance_list, total=len(guidance_list))


@app.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_waste(file: UploadFile = File(...)) -> PredictionResponse:
    """Validate uploaded image, run trained model + Grad-CAM, and persist prediction history."""
    if not classifier_service.loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is currently unavailable.",
        )

    # Read up to MAX_UPLOAD_SIZE_BYTES + 1 to enforce size limit before processing
    raw_bytes = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_SIZE_BYTES:
        max_mb = MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded file exceeds the {max_mb:.1f} MB size limit.",
        )

    try:
        result = classifier_service.predict(
            raw_bytes=raw_bytes,
            filename=file.filename,
            content_type=file.content_type,
        )
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {exc}",
        ) from exc

    meta = result["image_metadata"]
    prediction_id, created_at = db.insert_prediction(
        image_filename=meta["filename"],
        image_format=meta["format"],
        image_width=meta["width"],
        image_height=meta["height"],
        image_size_bytes=meta["size_bytes"],
        image_sha256=meta["sha256"],
        predicted_category=result["predicted_category"],
        confidence=result["confidence"],
        top_three=result["top_three"],
        gradcam_available=result["gradcam_available"],
    )

    return PredictionResponse(
        prediction_id=prediction_id,
        predicted_category=result["predicted_category"],
        confidence=result["confidence"],
        top_three=result["top_three"],
        gradcam_available=result["gradcam_available"],
        gradcam_image=result["gradcam_image"],
        gradcam_explanation=result["gradcam_explanation"],
        disposal_guidance=result["disposal_guidance"],
        image_metadata=meta,
        created_at=created_at,
    )


@app.get("/api/v1/history", response_model=HistoryResponse, tags=["History"])
def get_history(limit: int = Query(default=100, ge=1, le=500)) -> HistoryResponse:
    """Retrieve stored prediction history and dashboard summary counts."""
    items, summary = db.list_predictions(limit=limit)
    return HistoryResponse(items=items, total=len(items), summary=summary)


@app.delete("/api/v1/history/{prediction_id}", response_model=DeleteHistoryResponse, tags=["History"])
def delete_history_item(prediction_id: int) -> DeleteHistoryResponse:
    """Delete a prediction record by its ID."""
    deleted = db.delete_prediction(prediction_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record with id={prediction_id} not found.",
        )
    return DeleteHistoryResponse(
        deleted=True,
        id=prediction_id,
        message=f"Prediction {prediction_id} deleted successfully.",
    )
