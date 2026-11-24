"""Model loading and CPU-friendly single-image inference."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

from training.constants import CLASS_NAMES, DISCLAIMER, NUM_CLASSES
from training.model import build_model, default_meta, load_checkpoint
from training.preprocess import DEFAULT_MEAN, DEFAULT_STD, normalize, resize, validate_stack

log = logging.getLogger("hpa.inference")

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = BACKEND_DIR / "models" / "hpa_mobilenetv2.pt"


class ModelNotAvailable(RuntimeError):
    pass


class Predictor:
    """Wraps the 4-channel MobileNetV2: preprocessing, sigmoid, thresholds.

    Batch size 1, eval mode, inference_mode, CPU by default. A lock serializes calls,
    because Grad-CAM uses module hooks and a small CPU host gains nothing from
    running two forward passes at once.
    """

    def __init__(self, model_path: str | Path | None = None, device: str | None = None,
                 allow_untrained: bool | None = None, image_size: int | None = None):
        self.device = device or os.environ.get("DEVICE", "cpu")
        self.model_path = Path(model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
        allow_untrained = (os.environ.get("ALLOW_UNTRAINED", "0") == "1") if allow_untrained is None else allow_untrained
        self.lock = threading.Lock()
        self.model = None
        self.meta: dict = {}
        self.trained = False
        threads = os.environ.get("TORCH_THREADS")
        if threads:
            torch.set_num_threads(int(threads))

        if self.model_path.is_file():
            self.model, self.meta = load_checkpoint(self.model_path, map_location="cpu")
            self.trained = not self.meta.get("synthetic", False)
            log.info("loaded %s (trained on %s data)", self.model_path,
                     "synthetic" if self.meta.get("synthetic") else "HPA")
        elif allow_untrained:
            log.warning("No model at %s; ALLOW_UNTRAINED=1 so serving random-head weights", self.model_path)
            self.model = build_model(pretrained=False).eval()
            self.meta = default_meta(224, DEFAULT_MEAN, DEFAULT_STD)
        if self.model is not None:
            self.model.to(self.device).eval()
        size_override = image_size or os.environ.get("INFERENCE_SIZE")
        self.image_size = int(size_override) if size_override else int(self.meta.get("image_size", 224))

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def require(self):
        if not self.loaded:
            raise ModelNotAvailable(
                f"No trained model at {self.model_path}. Train one (python -m training.train) or set ALLOW_UNTRAINED=1.")

    @property
    def thresholds(self) -> np.ndarray:
        return np.asarray(self.meta.get("thresholds", [0.5] * NUM_CLASSES), dtype=np.float32)

    def to_tensor(self, img_u8: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        """(H, W, 4) uint8 -> ([1, 4, S, S] tensor, resized uint8 image)."""
        validate_stack(img_u8)
        small = resize(img_u8, self.image_size)
        x = normalize(small, self.meta.get("mean", DEFAULT_MEAN), self.meta.get("std", DEFAULT_STD))
        return torch.from_numpy(x)[None].to(self.device), small

    def predict_probs(self, img_u8: np.ndarray) -> np.ndarray:
        self.require()
        x, _ = self.to_tensor(img_u8)
        with self.lock, torch.inference_mode():
            return torch.sigmoid(self.model(x))[0].float().cpu().numpy()

    def format(self, probs: np.ndarray, input_mode: str, warnings: list[str], ms: float, top_k: int = 5) -> dict:
        th = self.thresholds
        rows = [{"label": CLASS_NAMES[k], "class_id": k, "probability": round(float(probs[k]), 5),
                 "threshold": round(float(th[k]), 4), "predicted": bool(probs[k] >= th[k])}
                for k in range(NUM_CLASSES)]
        ranked = sorted(rows, key=lambda r: -r["probability"])
        warnings = list(warnings)
        if not self.trained:
            warnings.append("The served model is NOT trained on HPA data (untrained or synthetic smoke-test weights); "
                            "outputs are meaningless.")
        if input_mode == "demo_rgb":
            warnings.append("DEMO MODE: an ordinary RGB image was uploaded. The model expects 4 separate HPA channels "
                            "(red=microtubules, green=protein, blue=nucleus, yellow=ER); yellow was approximated as "
                            "min(R, G). Predictions are illustrative only.")
        return {
            "predictions": [r for r in ranked if r["predicted"]],
            "top_predictions": ranked[:top_k],
            "all_probabilities": rows,
            "model": "MobileNetV2",
            "num_classes": NUM_CLASSES,
            "input_mode": input_mode,
            "image_size": self.image_size,
            "threshold_strategy": self.meta.get("threshold_strategy", "fixed_0.5"),
            "model_trained": self.trained,
            "warnings": warnings,
            "inference_ms": round(ms, 1),
            "disclaimer": DISCLAIMER,
        }

    def predict(self, img_u8: np.ndarray, input_mode: str = "hpa_4channel", warnings: list[str] | None = None,
                top_k: int = 5) -> dict:
        t0 = time.perf_counter()
        probs = self.predict_probs(img_u8)
        return self.format(probs, input_mode, warnings or [], (time.perf_counter() - t0) * 1000, top_k)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters()) if self.model is not None else 0
