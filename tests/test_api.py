import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.inference import Predictor
from backend.app.schemas import ExplainResponse, ModelInfo, PredictResponse
from tests.conftest import png_bytes


@pytest.fixture
def client(tiny_checkpoint, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tiny_checkpoint))
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def files(pngs):
    return {c: (f"x_{c}.png", b, "image/png") for c, b in pngs.items()}


def test_predictor_direct(tiny_checkpoint, rng):
    p = Predictor(tiny_checkpoint)
    out = p.predict(rng.integers(0, 255, (128, 128, 4), dtype=np.uint8))
    PredictResponse(**out)
    assert len(out["all_probabilities"]) == 28
    assert all(r["probability"] >= 0.4 for r in out["predictions"])  # thresholds from the checkpoint
    assert out["top_predictions"][0]["probability"] == max(r["probability"] for r in out["all_probabilities"])
    assert not out["model_trained"] and any("NOT trained" in w for w in out["warnings"])


def test_health_and_model_info(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"]
    info = client.get("/model-info").json()
    ModelInfo(**info)
    assert info["num_classes"] == 28 and info["input_channels"] == ["red", "green", "blue", "yellow"]
    assert info["parameters"] > 2_000_000


def test_predict_four_channels(client, channel_pngs):
    r = client.post("/predict", files=files(channel_pngs))
    assert r.status_code == 200, r.text
    body = r.json()
    PredictResponse(**body)
    assert body["input_mode"] == "hpa_4channel" and body["model"] == "MobileNetV2" and body["num_classes"] == 28
    assert {"label", "probability"} <= set(body["top_predictions"][0])


def test_predict_missing_channel_is_422(client, channel_pngs):
    del channel_pngs["green"]
    r = client.post("/predict", files=files(channel_pngs))
    assert r.status_code == 422 and "green" in r.json()["detail"]


def test_predict_rgb_is_demo_mode(client, rng):
    rgb = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    r = client.post("/predict", files={"image": ("photo.png", png_bytes(rgb), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["input_mode"] == "demo_rgb" and any("DEMO MODE" in w for w in body["warnings"])


def test_predict_packed_npy(client, rng):
    buf = io.BytesIO()
    np.save(buf, rng.integers(0, 255, (64, 64, 4), dtype=np.uint8))
    r = client.post("/predict", files={"image": ("cell.npy", buf.getvalue(), "application/octet-stream")})
    assert r.status_code == 200 and r.json()["input_mode"] == "packed_4channel"


def test_explain_returns_gradcam(client, channel_pngs):
    r = client.post("/explain", files=files(channel_pngs), data={"class_index": "7"})
    assert r.status_code == 200, r.text
    body = r.json()
    ExplainResponse(**body)
    assert body["selected_class"]["class_id"] == 7
    for key in ("original", "heatmap", "overlay"):
        assert body["images"][key].startswith("data:image/png;base64,")
    assert set(body["images"]["channels"]) == {"red", "green", "blue", "yellow"}
    assert body["images"]["saliency_overlay"].startswith("data:image/png;base64,")
    assert abs(sum(body["channel_attribution"].values()) - 1) < 1e-3
    assert "not" in body["interpretation_note"].lower()


def test_explain_bad_class_index(client, channel_pngs):
    r = client.post("/explain", files=files(channel_pngs), data={"class_index": "28"})
    assert r.status_code == 422


def test_no_model_returns_503(tmp_path, monkeypatch, channel_pngs):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
    monkeypatch.setenv("ALLOW_UNTRAINED", "0")
    from backend.app.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", files=files(channel_pngs)).status_code == 503
