"""Pydantic schemas for WasteClassifierAI API responses."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TopPrediction(BaseModel):
    category: str
    confidence: float = Field(..., description="Confidence percentage (0-100)")
    probability: float = Field(..., description="Softmax probability (0-1)")


class DisposalGuidance(BaseModel):
    category: str
    display_name: str
    recyclable_status: str
    bin_suggestion: str
    description: str
    common_examples: list[str]
    general_recycling_guidance: list[str]
    local_rules_disclaimer: str
    preparation_tips: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    database_ready: bool
    selected_architecture: str | None = None
    device: str


class ModelInfoResponse(BaseModel):
    model_name: str
    selected_architecture: str
    num_classes: int
    classes: list[str]
    used_pretrained_weights: bool
    total_parameters: int
    gradcam_supported: bool
    gradcam_target_layer: str
    device: str
    preprocessing: dict
    evaluation_summary: dict


class ClassesResponse(BaseModel):
    classes: list[DisposalGuidance]
    total: int


class PredictionResponse(BaseModel):
    prediction_id: int
    predicted_category: str
    confidence: float = Field(..., description="Confidence percentage (0-100)")
    top_three: list[TopPrediction]
    gradcam_available: bool
    gradcam_image: str | None = Field(
        default=None,
        description="Base64 PNG data URL of Grad-CAM overlay when available",
    )
    gradcam_explanation: str
    disposal_guidance: DisposalGuidance
    image_metadata: dict
    created_at: str


class HistoryItem(BaseModel):
    id: int
    image_filename: str
    image_format: str
    image_width: int
    image_height: int
    image_size_bytes: int
    image_sha256: str
    predicted_category: str
    confidence: float
    top_three: list[TopPrediction]
    gradcam_available: bool
    created_at: str


class HistorySummary(BaseModel):
    total_predictions: int
    most_frequent_category: str | None
    category_distribution: dict[str, int]


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    summary: HistorySummary


class DeleteHistoryResponse(BaseModel):
    deleted: bool
    id: int
    message: str
