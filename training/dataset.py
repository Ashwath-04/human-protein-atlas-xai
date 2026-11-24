"""Labels, synthetic smoke data, resized-image cache and the PyTorch Dataset."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .constants import CHANNELS, NUM_CLASSES
from .preprocess import DEFAULT_MEAN, DEFAULT_STD, load_sample, normalize, resize

# ------------------------------------------------------------------- labels


def parse_labels(target: str | float) -> list[int]:
    """'16 0 25' -> [0, 16, 25]. Validates range and rejects empty targets."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"Empty or non-string target: {target!r}")
    labels = sorted({int(t) for t in target.split()})
    bad = [l for l in labels if not 0 <= l < NUM_CLASSES]
    if bad:
        raise ValueError(f"Label(s) {bad} outside [0, {NUM_CLASSES - 1}] in {target!r}")
    return labels


def to_multi_hot(labels: list[int]) -> np.ndarray:
    y = np.zeros(NUM_CLASSES, dtype=np.float32)
    y[labels] = 1.0
    return y


def read_labels(csv_path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read train.csv (Id, Target) -> (dataframe, multi-hot matrix [N, 28])."""
    df = pd.read_csv(csv_path, dtype={"Id": str, "Target": str})
    if not {"Id", "Target"} <= set(df.columns):
        raise ValueError(f"{csv_path} must contain Id and Target columns, found {list(df.columns)}")
    df = df.dropna(subset=["Id", "Target"]).drop_duplicates("Id").reset_index(drop=True)
    y = np.stack([to_multi_hot(parse_labels(t)) for t in df["Target"]])
    return df, y


def available_ids(image_dir: str | Path) -> set[str]:
    """Ids for which all four channel PNGs exist (supports partial downloads)."""
    counts: dict[str, int] = {}
    suffixes = {f"_{c}.png" for c in CHANNELS}
    for p in Path(image_dir).iterdir():
        name = p.name
        for s in suffixes:
            if name.endswith(s):
                key = name[: -len(s)]
                counts[key] = counts.get(key, 0) + 1
                break
    return {k for k, v in counts.items() if v == len(CHANNELS)}


# ---------------------------------------------------------- synthetic data


def make_synthetic_dataset(out_dir: str | Path, n: int = 96, size: int = 128, seed: int = 0) -> Path:
    """Write a tiny HPA-format dataset (train.csv + 4 PNGs per id) for smoke tests.

    Each class k adds a bright green blob at a class-specific grid position, so labels
    are learnable and Grad-CAM has something spatial to find. Blue/red/yellow carry
    generic "nucleus"/"cytoskeleton"/"ER" texture. This is not biological data.
    """
    out_dir = Path(out_dir)
    img_dir = out_dir / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    grid = [(int((k % 7 + 0.5) * size / 7), int((k // 7 + 0.5) * size / 4)) for k in range(NUM_CLASSES)]
    # Skewed label frequencies, like the real data.
    freq = 1.0 / (1.0 + np.arange(NUM_CLASSES)) ** 0.7
    freq /= freq.sum()
    rows = []
    for i in range(n):
        k = rng.integers(1, 4)
        labels = sorted(set(rng.choice(NUM_CLASSES, size=k, p=freq).tolist()))
        green = rng.normal(8, 3, (size, size))
        for c in labels:
            cx, cy = grid[c]
            green += 220 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (size / 18) ** 2))
        blue = 40 + 150 * (np.sin(xx / 9 + rng.uniform(0, 6)) * np.sin(yy / 9 + rng.uniform(0, 6)) > 0.6)
        red = rng.normal(30, 12, (size, size))
        yellow = rng.normal(35, 12, (size, size))
        uid = f"synthetic-{i:05d}"
        for name, arr in zip(CHANNELS, (red, green, blue, yellow)):
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(img_dir / f"{uid}_{name}.png")
        rows.append({"Id": uid, "Target": " ".join(map(str, labels))})
    pd.DataFrame(rows).to_csv(out_dir / "train.csv", index=False)
    return out_dir


# ------------------------------------------------------------- image cache


class ImageCache:
    """Fixed-size uint8 memmap [N, S, S, 4] of resized images, row-aligned with ids."""

    def __init__(self, path: str | Path, n: int, size: int):
        self.path, self.n, self.size = str(path), n, size
        self._mm = None

    @property
    def shape(self):
        return (self.n, self.size, self.size, len(CHANNELS))

    def open(self, mode: str = "r"):
        if self._mm is None or mode != "r":
            self._mm = np.memmap(self.path, dtype=np.uint8, mode=mode, shape=self.shape)
        return self._mm

    def __getitem__(self, i: int) -> np.ndarray:
        return np.asarray(self.open()[i])

    def __getstate__(self):  # memmaps are reopened lazily inside DataLoader workers
        state = self.__dict__.copy()
        state["_mm"] = None
        return state


# ---------------------------------------------------------------- augment


def augment_geometry(img: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """Random resized crop + dihedral (rot90/flip) on (H, W, 4) uint8; stays uint8."""
    h, w, _ = img.shape
    lo, hi = cfg.get("random_resized_crop") or (1.0, 1.0)
    if hi < 1.0 or lo < 1.0:
        scale = rng.uniform(lo, hi)
        ch, cw = max(8, int(h * np.sqrt(scale))), max(8, int(w * np.sqrt(scale)))
        y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        img = resize(np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw]), h)
    if cfg.get("flips_rot90", True):
        img = np.rot90(img, k=int(rng.integers(0, 4)))
        if rng.random() < 0.5:
            img = img[:, ::-1]
    return np.ascontiguousarray(img)


def augment(img: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """Label-preserving augmentation of (H, W, 4) uint8 -> float32 in [0, 1] (geometry + intensity)."""
    x = augment_geometry(img, rng, cfg).astype(np.float32) / 255.0
    j = float(cfg.get("intensity_jitter", 0.0))
    if j > 0:
        gain = rng.uniform(1 - j, 1 + j, size=(1, 1, x.shape[2])).astype(np.float32)
        bias = rng.uniform(-j / 10, j / 10, size=(1, 1, x.shape[2])).astype(np.float32)
        x = np.clip(x * gain + bias, 0.0, 1.0)
    return np.ascontiguousarray(x)


# ---------------------------------------------------------------- dataset


class HPADataset(Dataset):
    """Multi-label HPA dataset reading either PNGs or a resized memmap cache.

    Returns (x [4, S, S], y [28] float32, index). x is normalized float32, or, with
    ``as_uint8=True``, raw uint8 after geometric augmentation only: the training loop
    then does /255, intensity jitter and normalization on the GPU (see ``gpu_prepare``),
    which moves 4x fewer bytes between DataLoader worker processes.
    """

    def __init__(
        self,
        ids: list[str],
        labels: np.ndarray,
        image_size: int,
        image_dir: str | Path | None = None,
        cache: ImageCache | None = None,
        cache_rows: np.ndarray | None = None,
        mean=DEFAULT_MEAN,
        std=DEFAULT_STD,
        augment_cfg: dict | None = None,
        seed: int = 0,
        as_uint8: bool = False,
    ):
        if cache is None and image_dir is None:
            raise ValueError("Provide image_dir or cache")
        if cache is not None and (cache_rows is None or len(cache_rows) != len(ids)):
            raise ValueError("cache_rows must align with ids")
        self.ids, self.labels = list(ids), labels.astype(np.float32)
        self.image_size, self.image_dir = image_size, image_dir
        self.cache, self.cache_rows = cache, cache_rows
        self.mean, self.std = mean, std
        self.augment_cfg = augment_cfg
        self.seed = seed
        self.epoch = 0
        self.as_uint8 = as_uint8
        self._rng, self._rng_pid = None, None

    def _aug_rng(self) -> np.random.Generator:
        """One generator per process, advancing across epochs (works with persistent workers).

        Seeded from torch.initial_seed(), which DataLoader makes unique per worker and
        derives from the global torch seed.
        """
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            self._rng = np.random.default_rng((torch.initial_seed() % 2**63, self.seed))
            self._rng_pid = pid
        return self._rng

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_rng"], state["_rng_pid"] = None, None
        return state

    def __len__(self) -> int:
        return len(self.ids)

    def load_uint8(self, i: int) -> np.ndarray:
        if self.cache is not None:
            img = self.cache[int(self.cache_rows[i])]
        else:
            img = load_sample(self.image_dir, self.ids[i])
        return resize(img, self.image_size)

    def __getitem__(self, i: int):
        img = self.load_uint8(i)
        y = torch.from_numpy(self.labels[i])
        if self.as_uint8:
            if self.augment_cfg is not None:
                img = augment_geometry(img, self._aug_rng(), self.augment_cfg)
            return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), y, i
        if self.augment_cfg is not None:
            x01 = augment(img, self._aug_rng(), self.augment_cfg)
            m = np.asarray(self.mean, np.float32)[:, None, None]
            s = np.asarray(self.std, np.float32)[:, None, None]
            x = (x01.transpose(2, 0, 1) - m) / s
        else:
            x = normalize(img, self.mean, self.std)
        return torch.from_numpy(np.ascontiguousarray(x)), y, i
