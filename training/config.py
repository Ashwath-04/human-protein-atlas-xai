"""Config loading: YAML base + mode profile + environment overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"

# env var -> (section, key, type)
ENV_OVERRIDES = {
    "DATA_FRACTION": ("run", "data_fraction", float),
    "MAX_SAMPLES": ("run", "max_samples", int),
    "IMAGE_SIZE": ("run", "image_size", int),
    "EPOCHS": ("run", "epochs", int),
    "BATCH_SIZE": ("run", "batch_size", int),
    "NUM_WORKERS": ("data", "num_workers", int),
    "LOSS": ("train", "loss", str),
    "LR": ("train", "lr", float),
}

# Profile keys that live in other sections rather than in `run`.
PROFILE_REDIRECTS = {
    "pretrained": ("model", "pretrained"),
    "num_workers": ("data", "num_workers"),
    "use_cache": ("data", "use_cache"),
}


def load_config(path: str | Path | None = None, mode: str | None = None, overrides: dict | None = None) -> dict:
    """Return a resolved config dict.

    The selected mode profile is flattened into ``cfg["run"]`` (image_size, epochs,
    batch_size, data_fraction, max_samples). Paths are resolved to absolute paths.
    """
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mode = mode or os.environ.get("MODE") or cfg.get("mode", "dev")
    if mode not in cfg["modes"]:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {list(cfg['modes'])}")
    cfg["mode"] = mode

    run = {"data_fraction": 1.0, "max_samples": None}
    for key, value in copy.deepcopy(cfg["modes"][mode]).items():
        if key in PROFILE_REDIRECTS:
            section, k = PROFILE_REDIRECTS[key]
            cfg[section][k] = value
        else:
            run[key] = value
    cfg["run"] = run

    for env, (section, key, cast) in ENV_OVERRIDES.items():
        if os.environ.get(env):
            cfg[section][key] = cast(os.environ[env])

    for dotted, value in (overrides or {}).items():
        section, key = dotted.split(".", 1)
        cfg.setdefault(section, {})[key] = value

    cfg["paths"] = {k: str((ROOT / v).resolve()) for k, v in cfg["paths"].items()}
    return cfg


def real_data_available(cfg: dict) -> bool:
    return Path(cfg["paths"]["train_csv"]).is_file() and Path(cfg["paths"]["image_dir"]).is_dir()
