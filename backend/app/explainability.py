"""Grad-CAM explanations for the inference API."""

from __future__ import annotations

import base64
import time

import numpy as np

from training.constants import CHANNELS, CLASS_NAMES
from training.gradcam import GradCAM, gradient_x_input, heatmap_rgb, overlay
from training.preprocess import colorize_channel, composite_rgb, to_png_bytes

from .inference import Predictor

INTERPRETATION_NOTE = (
    "Grad-CAM highlights the spatial regions whose features most increased the selected class score. "
    "It explains the model's evidence, not the biology: a highlighted region is not proof that the protein "
    "localizes there, and the map is coarse (upsampled from a low-resolution feature grid)."
)


def data_url(arr: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(to_png_bytes(arr)).decode("ascii")


def explain(predictor: Predictor, img_u8: np.ndarray, class_index: int | None, input_mode: str,
            warnings: list[str]) -> dict:
    predictor.require()
    t0 = time.perf_counter()
    x, small = predictor.to_tensor(img_u8)
    with predictor.lock:
        engine = GradCAM(predictor.model)
        try:
            cam, probs_t = engine(x, class_index)
            cam_res = int(engine._acts.shape[-1])
        finally:
            engine.remove()
        probs = probs_t.numpy()
        idx = int(np.argmax(probs)) if class_index is None else int(class_index)
        saliency, share = gradient_x_input(predictor.model, x, idx)
    ms = (time.perf_counter() - t0) * 1000

    prediction = predictor.format(probs, input_mode, warnings, ms)
    selected = prediction["all_probabilities"][idx]
    comp = composite_rgb(small)
    return {
        "prediction": prediction,
        "selected_class": selected,
        "images": {
            "original": data_url(comp),
            "channels": {c: data_url(colorize_channel(small[..., i], c)) for i, c in enumerate(CHANNELS)},
            "heatmap": data_url(heatmap_rgb(cam)),
            "overlay": data_url(overlay(comp, cam)),
            "saliency_overlay": data_url(overlay(comp, saliency)),
        },
        "cam_resolution": cam_res,
        "channel_attribution": {c: round(float(v), 4) for c, v in zip(CHANNELS, share)},
        "explain_ms": round(ms, 1),
        "interpretation_note": INTERPRETATION_NOTE + f" Selected class: {CLASS_NAMES[idx]}.",
    }
