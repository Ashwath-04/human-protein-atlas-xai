"""FastAPI inference service: /health, /model-info, /predict, /explain.

Run locally (from backend/):
    uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from training.constants import CHANNEL_DESCRIPTIONS, CHANNELS, CLASS_NAMES, DISCLAIMER, NUM_CLASSES
from training.preprocess import (ChannelValidationError, load_channel_set, load_packed, rgb_to_four_channel)

from . import explainability
from .inference import ModelNotAvailable, Predictor
from .schemas import ExplainResponse, HealthResponse, ModelInfo, PredictResponse

VERSION = "1.0.0"
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "10")) * 1024 * 1024

logging.basicConfig(level=logging.INFO)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor()
    yield
    state.clear()


app = FastAPI(
    title="HPA Protein Localization API",
    description="MobileNetV2 (4-channel) multi-label classifier for Human Protein Atlas images, with Grad-CAM. "
                + DISCLAIMER,
    version=VERSION,
    lifespan=lifespan,
)

origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=os.environ.get("ALLOWED_ORIGIN_REGEX", r"https://.*\.vercel\.app"),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def predictor() -> Predictor:
    return state["predictor"]


async def _read(f: UploadFile | None) -> bytes | None:
    if f is None:
        return None
    data = await f.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{f.filename}: file exceeds {MAX_UPLOAD_BYTES // 1024 // 1024} MB")
    if not data:
        raise HTTPException(422, f"{f.filename}: empty file")
    return data


async def parse_inputs(red, green, blue, yellow, image) -> tuple[np.ndarray, str, list[str]]:
    """Return (H, W, 4) uint8, input mode, warnings.

    Accepted inputs, in priority order:
      * red, green, blue, yellow  - four single-channel images (the real HPA format)
      * image=.npy (H,W,4)/(4,H,W) or RGBA PNG/TIFF (alpha = yellow) - packed 4-channel
      * image=RGB/grayscale picture - DEMO MODE, channels approximated
    """
    channel_files = {"red": red, "green": green, "blue": blue, "yellow": yellow}
    provided = [c for c, f in channel_files.items() if f is not None]
    try:
        if provided:
            if len(provided) != 4:
                missing = [c for c in CHANNELS if c not in provided]
                raise HTTPException(422, f"Upload all four channels; missing: {', '.join(missing)}")
            data = {c: await _read(f) for c, f in channel_files.items()}
            return load_channel_set(data), "hpa_4channel", []
        if image is None:
            raise HTTPException(422, "Provide red/green/blue/yellow channel files or a single 'image' file.")
        raw = await _read(image)
        name = (image.filename or "").lower()
        if name.endswith(".npy"):
            return load_packed(raw, name), "packed_4channel", []
        try:
            return load_packed(raw, name), "packed_4channel", [
                "RGBA image interpreted as packed 4-channel (alpha = yellow/ER)."]
        except ChannelValidationError:
            return rgb_to_four_channel(raw), "demo_rgb", []
    except ChannelValidationError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/health", response_model=HealthResponse)
def health():
    p = predictor()
    return {"status": "ok" if p.loaded else "degraded", "model_loaded": p.loaded, "model_trained": p.trained,
            "device": p.device, "version": VERSION}


@app.get("/model-info", response_model=ModelInfo)
def model_info():
    p = predictor()
    m = p.meta
    return {
        "model": "MobileNetV2",
        "architecture": "torchvision MobileNetV2 (ImageNet init), first conv widened to 4 input channels "
                        "(yellow filter = mean of pretrained red & green filters), head: Dropout + Linear(1280, 28), "
                        "sigmoid outputs",
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "input_channels": CHANNELS,
        "channel_descriptions": CHANNEL_DESCRIPTIONS,
        "image_size": p.image_size,
        "thresholds": [float(t) for t in p.thresholds],
        "threshold_strategy": m.get("threshold_strategy", "fixed_0.5"),
        "model_trained": p.trained,
        "parameters": p.n_parameters(),
        "training": m.get("train_config", {}),
        "test_metrics": m.get("test_metrics"),
        "test_metrics_fixed_0_5": m.get("test_metrics_fixed_0.5"),
        "split_counts": m.get("split_counts"),
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(
    red: UploadFile | None = File(None), green: UploadFile | None = File(None),
    blue: UploadFile | None = File(None), yellow: UploadFile | None = File(None),
    image: UploadFile | None = File(None), top_k: int = Form(5),
):
    img, mode, warnings = await parse_inputs(red, green, blue, yellow, image)
    try:
        return predictor().predict(img, mode, warnings, top_k=max(1, min(top_k, NUM_CLASSES)))
    except ModelNotAvailable as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/explain", response_model=ExplainResponse)
async def explain(
    red: UploadFile | None = File(None), green: UploadFile | None = File(None),
    blue: UploadFile | None = File(None), yellow: UploadFile | None = File(None),
    image: UploadFile | None = File(None), class_index: int | None = Form(None),
):
    if class_index is not None and not 0 <= class_index < NUM_CLASSES:
        raise HTTPException(422, f"class_index must be in [0, {NUM_CLASSES - 1}]")
    img, mode, warnings = await parse_inputs(red, green, blue, yellow, image)
    try:
        return explainability.explain(predictor(), img, class_index, mode, warnings)
    except ModelNotAvailable as exc:
        raise HTTPException(503, str(exc)) from exc
