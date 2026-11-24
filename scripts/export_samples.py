"""Export a few held-out TEST images as downloadable/clickable samples for the frontend.

Writes frontend/public/samples/<id>/{red,green,blue,yellow}.png (resized to 512 max,
the competition's native size) and frontend/public/samples/samples.json.
HPA images are licensed CC BY-SA by the Human Protein Atlas (proteinatlas.org).

    python scripts/export_samples.py --mode dev --n 6
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.config import load_config  # noqa: E402
from training.constants import CHANNELS, CLASS_NAMES  # noqa: E402
from training.dataset import parse_labels  # noqa: E402
from training.preprocess import composite_rgb, load_sample, resize  # noqa: E402

OUT = ROOT / "frontend" / "public" / "samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default=None)
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(mode=args.mode)
    splits = pd.read_csv(Path(cfg["paths"]["splits_dir"]) / f"{cfg['mode']}_splits.csv", dtype={"Id": str, "Target": str})
    test = splits[splits["split"] == "test"].sample(frac=1.0, random_state=cfg["seed"])
    picks, seen = [], set()
    for _, r in test.iterrows():  # one sample per distinct first label, for variety
        labels = parse_labels(r["Target"])
        if labels[0] not in seen:
            seen.add(labels[0])
            picks.append((r["Id"], labels))
        if len(picks) >= args.n:
            break
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    manifest = []
    for uid, labels in picks:
        img = load_sample(cfg["paths"]["image_dir"], uid)
        if img.shape[0] > 512:
            img = resize(img, 512)
        d = OUT / uid
        d.mkdir()
        for i, c in enumerate(CHANNELS):
            Image.fromarray(img[..., i]).save(d / f"{c}.png", optimize=True)
        Image.fromarray(composite_rgb(resize(img, 160))).save(d / "thumb.png", optimize=True)
        manifest.append({"id": uid, "labels": [CLASS_NAMES[k] for k in labels], "split": "test"})
    (OUT / "samples.json").write_text(json.dumps(manifest, indent=1))
    print(f"exported {len(manifest)} samples to {OUT}")


if __name__ == "__main__":
    main()
