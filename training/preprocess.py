"""4-channel image I/O, validation, resizing and normalization.

Shared by the training pipeline and the inference API, so it depends only on
numpy and Pillow. Images are handled as uint8 arrays of shape (H, W, 4) in the
channel order red, green, blue, yellow until normalization produces a float32
(4, H, W) tensor-ready array.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Mapping

import numpy as np
from PIL import Image

from .constants import CHANNEL_COLORS, CHANNELS

# Fallback statistics (0-1 scale). `prepare_data.py` measures the real values on the
# training split and stores them in the checkpoint; these are only used before that.
DEFAULT_MEAN = (0.08, 0.05, 0.05, 0.08)
DEFAULT_STD = (0.13, 0.09, 0.14, 0.13)

MIN_SIDE = 32
MAX_SIDE = 4096


class ChannelValidationError(ValueError):
    """Raised when a channel set cannot be turned into a valid 4-channel image."""


Source = str | Path | bytes | BinaryIO


def _open(source: Source) -> Image.Image:
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        img = Image.open(source)
        img.load()
    except Exception as exc:  # PIL raises many types for corrupt input
        raise ChannelValidationError(f"Could not decode image: {exc}") from exc
    return img


def to_uint8_gray(img: Image.Image) -> np.ndarray:
    """Convert any single-channel microscopy image to uint8 (H, W).

    Handles 8-bit, 16-bit and float images. A colour image is reduced with a
    per-pixel max, which recovers the signal from pseudo-coloured single-channel
    exports (e.g. a green-tinted RGB rendering of the green channel).
    """
    if img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        hi = float(arr.max())
        arr = arr / hi * 255.0 if hi > 255 else arr
        return np.clip(arr, 0, 255).astype(np.uint8)
    if img.mode == "L":
        return np.asarray(img, dtype=np.uint8)
    if img.mode in ("RGB", "RGBA", "P", "LA", "CMYK"):
        return np.asarray(img.convert("RGB"), dtype=np.uint8).max(axis=2)
    return np.asarray(img.convert("L"), dtype=np.uint8)


def load_channel(source: Source) -> np.ndarray:
    return to_uint8_gray(_open(source))


def load_channel_set(sources: Mapping[str, Source]) -> np.ndarray:
    """Load {red, green, blue, yellow} single-channel files into (H, W, 4) uint8."""
    missing = [c for c in CHANNELS if c not in sources or sources[c] is None]
    if missing:
        raise ChannelValidationError(f"Missing channel(s): {', '.join(missing)}. Expected {CHANNELS}.")
    arrays = {c: load_channel(sources[c]) for c in CHANNELS}
    validate_channels(arrays)
    return np.stack([arrays[c] for c in CHANNELS], axis=-1)


def load_sample(image_dir: str | Path, image_id: str) -> np.ndarray:
    """Load a competition sample `<image_dir>/<id>_<channel>.png` as (H, W, 4)."""
    image_dir = Path(image_dir)
    return load_channel_set({c: image_dir / f"{image_id}_{c}.png" for c in CHANNELS})


def validate_channels(arrays: Mapping[str, np.ndarray]) -> list[str]:
    """Check shape consistency and basic sanity. Returns non-fatal warnings."""
    warnings: list[str] = []
    shapes = {c: a.shape for c, a in arrays.items()}
    for c, a in arrays.items():
        if a.ndim != 2:
            raise ChannelValidationError(f"Channel {c!r} must be 2-D after decoding, got shape {a.shape}.")
        h, w = a.shape
        if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
            raise ChannelValidationError(f"Channel {c!r} size {w}x{h} outside [{MIN_SIDE}, {MAX_SIDE}] px.")
    if len(set(shapes.values())) != 1:
        raise ChannelValidationError(f"All channels must share one size; got {shapes}.")
    for c, a in arrays.items():
        if int(a.max()) == int(a.min()):
            warnings.append(f"Channel {c!r} is constant (value {int(a.max())}); predictions may be unreliable.")
    h, w = next(iter(shapes.values()))
    if h != w:
        warnings.append(f"Non-square image ({w}x{h}) will be resized to a square without cropping.")
    return warnings


def validate_stack(img: np.ndarray) -> None:
    if img.ndim != 3 or img.shape[2] != 4:
        raise ChannelValidationError(f"Expected (H, W, 4) image, got {img.shape}.")
    validate_channels({c: img[..., i] for i, c in enumerate(CHANNELS)})


def load_packed(source: Source, filename: str = "") -> np.ndarray:
    """Load one file holding all four channels: .npy (H,W,4)/(4,H,W) or RGBA PNG/TIFF.

    For RGBA images the alpha band is interpreted as the yellow channel.
    """
    if filename.lower().endswith(".npy"):
        raw = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
        try:
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception as exc:
            raise ChannelValidationError(f"Could not read .npy: {exc}") from exc
        if arr.ndim == 3 and arr.shape[0] == 4 and arr.shape[2] != 4:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ChannelValidationError(f".npy must have shape (H,W,4) or (4,H,W), got {arr.shape}.")
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32)
            arr = arr * 255.0 if arr.max() <= 1.0 else arr / max(arr.max(), 1.0) * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        validate_stack(arr)
        return np.ascontiguousarray(arr)
    img = _open(source)
    if img.mode != "RGBA":
        raise ChannelValidationError(f"Packed images must be RGBA (alpha = yellow); got mode {img.mode}.")
    arr = np.asarray(img, dtype=np.uint8).copy()
    validate_stack(arr)
    return arr


def rgb_to_four_channel(source: Source) -> np.ndarray:
    """DEMO MODE: approximate 4 channels from an ordinary RGB picture.

    red, green, blue are copied; yellow is approximated as min(R, G), the overlap a
    red+green composite renders as yellow. This is NOT equivalent to real HPA data.
    """
    rgb = np.asarray(_open(source).convert("RGB"), dtype=np.uint8)
    yellow = np.minimum(rgb[..., 0], rgb[..., 1])
    arr = np.dstack([rgb, yellow])
    validate_stack(arr)
    return arr


def resize(img: np.ndarray, size: int) -> np.ndarray:
    """Antialiased resize of (H, W, C) uint8 to (size, size, C)."""
    if img.shape[0] == size and img.shape[1] == size:
        return img
    chans = [
        np.asarray(Image.fromarray(img[..., i]).resize((size, size), Image.BILINEAR, reducing_gap=2.0))
        for i in range(img.shape[2])
    ]
    return np.stack(chans, axis=-1)


def normalize(img: np.ndarray, mean=DEFAULT_MEAN, std=DEFAULT_STD) -> np.ndarray:
    """(H, W, 4) uint8 -> (4, H, W) float32, per-channel standardized."""
    x = img.astype(np.float32).transpose(2, 0, 1) / 255.0
    m = np.asarray(mean, dtype=np.float32)[:, None, None]
    s = np.asarray(std, dtype=np.float32)[:, None, None]
    return (x - m) / s


def preprocess(img: np.ndarray, size: int, mean=DEFAULT_MEAN, std=DEFAULT_STD) -> np.ndarray:
    validate_stack(img)
    return normalize(resize(img, size), mean, std)


# ---------------------------------------------------------------- visualization

def composite_rgb(img: np.ndarray, weights: Mapping[str, float] | None = None) -> np.ndarray:
    """Additive pseudo-colour composite of the 4 channels -> (H, W, 3) uint8."""
    weights = weights or {"red": 0.8, "green": 1.0, "blue": 0.8, "yellow": 0.5}
    out = np.zeros(img.shape[:2] + (3,), dtype=np.float32)
    for i, c in enumerate(CHANNELS):
        out += (img[..., i:i + 1].astype(np.float32) / 255.0) * np.asarray(CHANNEL_COLORS[c], np.float32) * weights[c]
    return np.clip(out, 0, 255).astype(np.uint8)


def colorize_channel(channel: np.ndarray, name: str) -> np.ndarray:
    """Single channel (H, W) uint8 -> its pseudo-colour (H, W, 3) uint8."""
    color = np.asarray(CHANNEL_COLORS[name], np.float32)
    return (channel[..., None].astype(np.float32) / 255.0 * color).astype(np.uint8)


def to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return buf.getvalue()
