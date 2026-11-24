"""Pydantic response models for the inference API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

InputMode = Literal["hpa_4channel", "packed_4channel", "demo_rgb"]


class Prediction(BaseModel):
    label: str
    class_id: int = Field(ge=0, le=27)
    probability: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    predicted: bool = Field(description="probability >= class threshold")


class PredictResponse(BaseModel):
    predictions: list[Prediction] = Field(description="Classes at or above their decision threshold, highest first")
    top_predictions: list[Prediction] = Field(description="Top-k classes regardless of threshold")
    all_probabilities: list[Prediction] = Field(description="All 28 classes in class-id order")
    model: str = "MobileNetV2"
    num_classes: int = 28
    input_mode: InputMode
    image_size: int
    threshold_strategy: str
    model_trained: bool
    warnings: list[str] = []
    inference_ms: float
    disclaimer: str


class ChannelImages(BaseModel):
    red: str
    green: str
    blue: str
    yellow: str


class ExplainImages(BaseModel):
    original: str = Field(description="PNG data URL of the 4-channel pseudo-colour composite")
    channels: ChannelImages
    heatmap: str = Field(description="PNG data URL of the Grad-CAM heatmap")
    overlay: str = Field(description="PNG data URL of the heatmap blended onto the composite")
    saliency_overlay: str = Field(description="PNG data URL of the gradient x input map blended onto the composite")


class ExplainResponse(BaseModel):
    prediction: PredictResponse
    selected_class: Prediction
    images: ExplainImages
    method: str = "Grad-CAM on MobileNetV2 features[-1] (last 1280-channel conv block)"
    cam_resolution: int = Field(description="Side length of the coarse CAM grid before upsampling")
    channel_attribution: dict[str, float] = Field(
        description="Share of gradient x input evidence per channel (sums to 1)")
    explain_ms: float
    interpretation_note: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_trained: bool
    device: str
    version: str


class ModelInfo(BaseModel):
    model: str
    architecture: str
    num_classes: int
    class_names: list[str]
    input_channels: list[str]
    channel_descriptions: dict[str, str]
    image_size: int
    thresholds: list[float]
    threshold_strategy: str
    model_trained: bool
    parameters: int
    training: dict
    test_metrics: dict | None
    test_metrics_fixed_0_5: dict | None
    split_counts: dict | None
    disclaimer: str
