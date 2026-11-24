import io

import numpy as np
import pytest
from PIL import Image

from training.constants import CHANNELS
from training.model import build_model, default_meta, save_checkpoint
from training.preprocess import DEFAULT_MEAN, DEFAULT_STD


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def channel_arrays(rng):
    return {c: rng.integers(0, 255, (96, 96), dtype=np.uint8) for c in CHANNELS}


@pytest.fixture
def channel_pngs(channel_arrays):
    return {c: png_bytes(a) for c, a in channel_arrays.items()}


@pytest.fixture
def sample_dir(tmp_path, channel_arrays):
    for c, a in channel_arrays.items():
        Image.fromarray(a).save(tmp_path / f"abc-123_{c}.png")
    return tmp_path


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    """Random-weight checkpoint in the exported format (64 px for speed)."""
    path = tmp_path_factory.mktemp("models") / "hpa_mobilenetv2.pt"
    model = build_model(pretrained=False)
    meta = default_meta(64, DEFAULT_MEAN, DEFAULT_STD, synthetic=True, threshold_strategy="global")
    meta["thresholds"] = [0.4] * 28
    save_checkpoint(path, model, meta)
    return path
