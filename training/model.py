"""MobileNetV2 adapted to 4-channel HPA input with a 28-way multi-label head."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .constants import CHANNELS, CLASS_NAMES, NUM_CLASSES


def adapt_first_conv(conv: nn.Conv2d, in_channels: int = 4, yellow_init: str = "mean_rg") -> nn.Conv2d:
    """Return a copy of an RGB conv that accepts `in_channels` inputs.

    Pretrained RGB filters are copied to the red/green/blue inputs. The yellow
    (ER) filter is initialized as the mean of the red and green filters, since
    yellow is the red+green overlap in colour space; 'zeros' keeps the pretrained
    response identical at step 0, 'random' uses default init.
    """
    new = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, conv.dilation, conv.groups, conv.bias is not None)
    with torch.no_grad():
        w = conv.weight  # [out, 3, k, k]
        new.weight[:, :3] = w
        if yellow_init == "mean_rg":
            extra = 0.5 * (w[:, 0:1] + w[:, 1:2])
        elif yellow_init == "zeros":
            extra = torch.zeros_like(w[:, :1])
        elif yellow_init == "random":
            extra = new.weight[:, 3:4].clone()
        else:
            raise ValueError(f"unknown yellow_init {yellow_init!r}")
        new.weight[:, 3:] = extra.repeat(1, in_channels - 3, 1, 1)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def build_model(pretrained: bool = True, num_classes: int = NUM_CLASSES, in_channels: int = len(CHANNELS),
                dropout: float = 0.2, yellow_init: str = "mean_rg") -> nn.Module:
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v2(weights=weights)
    first = model.features[0][0]
    model.features[0][0] = adapt_first_conv(first, in_channels, yellow_init)
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.last_channel, num_classes))
    nn.init.zeros_(model.classifier[1].bias)
    return model


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Last conv block (1280 channels, stride 32): the standard Grad-CAM layer."""
    return model.features[-1]


# ----------------------------------------------------------- checkpoint I/O


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    meta = ckpt.get("meta", {})
    model = build_model(pretrained=False, num_classes=meta.get("num_classes", NUM_CLASSES),
                        in_channels=len(meta.get("channels", CHANNELS)), dropout=meta.get("dropout", 0.2))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, meta


def default_meta(image_size: int, mean, std, **extra) -> dict:
    return {
        "arch": "mobilenet_v2",
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "channels": CHANNELS,
        "image_size": int(image_size),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "thresholds": [0.5] * NUM_CLASSES,
        **extra,
    }


def write_meta_json(path: str | Path, meta: dict) -> None:
    Path(path).write_text(json.dumps(meta, indent=2))
