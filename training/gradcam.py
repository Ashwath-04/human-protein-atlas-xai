"""Grad-CAM for the 4-channel MobileNetV2, plus a CLI that renders example figures.

Grad-CAM (Selvaraju et al. 2017) weights the last conv block's feature maps by the
spatially-averaged gradient of one class logit, keeps the positive part and upsamples
it to the input size. It shows *which spatial regions most increased that class
score*; it is a model-attribution map, not evidence of biological causality.

    python -m training.gradcam --mode dev --checkpoint backend/models/hpa_mobilenetv2.pt --n 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import gradcam_target_layer

# Inferno anchors (perceptually ordered dark -> bright); interpolated to a 256 LUT.
_INFERNO = np.array([
    [0, 0, 4], [27, 12, 65], [74, 12, 107], [120, 28, 109], [165, 44, 96],
    [207, 68, 70], [237, 105, 37], [251, 155, 6], [252, 255, 164]], dtype=np.float32)
_LUT = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(_INFERNO)), _INFERNO[:, c])
                 for c in range(3)], axis=1).astype(np.uint8)


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module | None = None):
        self.model = model
        self.layer = target_layer or gradcam_target_layer(model)
        self._acts = None
        self._grads = None
        self._handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self):
        self._handle.remove()

    def __call__(self, x: torch.Tensor, class_index: int | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """x: [1, C, H, W]. Returns (cam [H, W] in [0, 1], sigmoid probabilities [num_classes])."""
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError(f"GradCAM expects a single image [1, C, H, W], got {tuple(x.shape)}")
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = x.detach().requires_grad_(False)
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.sigmoid(logits.detach())[0]
            idx = int(probs.argmax()) if class_index is None else int(class_index)
            logits[0, idx].backward()
        acts, grads = self._acts.detach(), self._grads.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)            # [1, K, 1, 1]
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))   # [1, 1, h, w]
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        hi = float(cam.max())
        cam = (cam / hi) if hi > 0 else torch.zeros_like(cam)
        return cam.cpu().numpy().astype(np.float32), probs.cpu()


def gradient_x_input(model: torch.nn.Module, x: torch.Tensor, class_index: int,
                     smooth: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Gradient x input attribution for one class (complements Grad-CAM).

    Returns (pixel map [H, W] in [0, 1], per-channel share [C] summing to 1). The pixel
    map is full resolution but noisy, so it is box-smoothed and clipped at the 99th
    percentile. The channel share answers a question Grad-CAM cannot: how much of the
    evidence came from the green protein channel vs. the red/blue/yellow landmarks.
    """
    model.eval()
    model.zero_grad(set_to_none=True)
    xg = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        model(xg)[0, int(class_index)].backward()
    attr = (xg.grad * xg).abs()[0].detach()                      # [C, H, W]
    share = attr.sum(dim=(1, 2))
    share = (share / share.sum().clamp_min(1e-12)).cpu().numpy().astype(np.float32)
    heat = attr.sum(0, keepdim=True)[None]                         # [1, 1, H, W]
    if smooth > 1:
        heat = F.avg_pool2d(heat, smooth, stride=1, padding=smooth // 2, count_include_pad=False)
    heat = heat[0, 0]
    hi = torch.quantile(heat.flatten(), 0.99)
    heat = (heat / hi).clamp(0, 1) if hi > 0 else torch.zeros_like(heat)
    model.zero_grad(set_to_none=True)
    return heat.cpu().numpy().astype(np.float32), share


def heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    """[H, W] in [0, 1] -> (H, W, 3) uint8 inferno heatmap."""
    return _LUT[np.clip((cam * 255).round(), 0, 255).astype(np.uint8)]


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """Blend heatmap onto an RGB image, weighting by activation so cold regions stay visible."""
    if rgb.shape[:2] != cam.shape:
        from PIL import Image
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(rgb.shape[1::-1], Image.BILINEAR),
                         dtype=np.float32) / 255.0
    a = (alpha * cam)[..., None]
    out = rgb.astype(np.float32) * (1 - a) + heatmap_rgb(cam).astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------- CLI


def render_example(img_u8, cam, probs, class_names, thresholds, true_labels, target_idx, path,
                   saliency=None, channel_share=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .constants import CHANNEL_DESCRIPTIONS, CHANNELS
    from .preprocess import colorize_channel, composite_rgb

    comp = composite_rgb(img_u8)
    fig = plt.figure(figsize=(15, 5.4))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 1, 1.25])
    ax = fig.add_subplot(gs[:, 0:2])
    ax.imshow(comp)
    ax.set_title("Original (composite of 4 channels)", fontsize=9, loc="left")
    ax.axis("off")
    for i, c in enumerate(CHANNELS):
        a = fig.add_subplot(gs[i // 2, 2 + i % 2])
        a.imshow(colorize_channel(img_u8[..., i], c))
        a.set_title(f"{c}: {CHANNEL_DESCRIPTIONS[c].split(' (')[0]}", fontsize=7, loc="left")
        a.axis("off")
    a = fig.add_subplot(gs[0, 4])
    a.imshow(heatmap_rgb(cam))
    a.set_title("Grad-CAM", fontsize=8, loc="left")
    a.axis("off")
    a = fig.add_subplot(gs[1, 4])
    a.imshow(overlay(comp, cam))
    a.set_title("Overlay", fontsize=8, loc="left")
    a.axis("off")
    if saliency is not None:
        a = fig.add_subplot(gs[0, 5])
        a.imshow(overlay(comp, saliency))
        a.set_title("Gradient x input", fontsize=8, loc="left")
        a.axis("off")
    if channel_share is not None:
        from .constants import CHANNEL_COLORS
        a = fig.add_subplot(gs[1, 5])
        cols = [np.asarray(CHANNEL_COLORS[c]) / 255 for c in CHANNELS]
        a.barh(CHANNELS[::-1], channel_share[::-1], color=cols[::-1], height=0.6)
        for i, v in enumerate(channel_share[::-1]):
            a.text(v + 0.02, i, f"{v:.0%}", va="center", fontsize=7)
        a.set_xlim(0, 1.15)
        a.set_title("Evidence by channel", fontsize=8, loc="left")
        a.tick_params(labelsize=7)
        a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(gs[:, 6])
    a.axis("off")
    order = np.argsort(-probs)[:6]
    lines = [f"Grad-CAM class: {class_names[target_idx]} ({probs[target_idx]:.2f})", "", "Top predictions:"]
    for k in order:
        mark = "✓" if probs[k] >= thresholds[k] else " "
        lines.append(f"{mark} {class_names[k]:<26s} {probs[k]:.2f}")
    lines += ["", "Ground truth:"] + [f"  {class_names[k]}" for k in true_labels]
    a.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
    fig.suptitle("Grad-CAM shows where the model's evidence is located; it does not establish biological causality.",
                 fontsize=8, color="#52514e", x=0.01, ha="left", y=0.02)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    from .config import ROOT, load_config
    from .constants import CHANNELS
    from .dataset import parse_labels
    from .model import load_checkpoint
    from .preprocess import normalize, resize
    from .train import load_prepared, make_datasets

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--checkpoint", default="backend/models/hpa_mobilenetv2.pt")
    ap.add_argument("--n", type=int, default=8, help="number of test examples to render")
    ap.add_argument("--out", default="reports/figures/gradcam")
    args = ap.parse_args(argv)

    cfg = load_config(mode=args.mode)
    ckpt = Path(args.checkpoint)
    model, meta = load_checkpoint(ckpt if ckpt.is_absolute() else ROOT / ckpt)
    df, data_meta = load_prepared(cfg)
    ds = make_datasets(cfg, df, data_meta, train_augment=False)["test"]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cam_engine = GradCAM(model)
    size, names, th = meta["image_size"], meta["class_names"], np.asarray(meta["thresholds"])

    # Choose examples covering distinct ground-truth primary classes.
    rng = np.random.default_rng(cfg["seed"])
    seen, picks = set(), []
    for i in rng.permutation(len(ds)):
        labels = parse_labels(df[df["split"] == "test"]["Target"].iloc[i])
        key = labels[-1]
        if key not in seen:
            seen.add(key)
            picks.append((int(i), labels))
        if len(picks) >= args.n:
            break
    shares = []
    for i, labels in picks:
        img = ds.load_uint8(i)
        x = torch.from_numpy(normalize(resize(img, size), meta["mean"], meta["std"]))[None]
        cam, probs = cam_engine(x)
        probs = probs.numpy()
        target = int(np.argmax(probs))
        sal, share = gradient_x_input(model, x, target)
        path = out / f"gradcam_{ds.ids[i]}.png"
        render_example(resize(img, size), cam, probs, names, th, labels, target, path, sal, share)
        shares.append(share)
        print(f"[gradcam] {path.name}: target={names[target]} p={probs[target]:.2f} truth={[names[k] for k in labels]}")
    cam_engine.remove()
    if shares:
        mean_share = np.mean(shares, axis=0)
        print("[gradcam] mean evidence share by channel:", {c: round(float(v), 3) for c, v in zip(CHANNELS, mean_share)})


if __name__ == "__main__":
    main()
