"""Predict the unlabeled Kaggle test set and write a submission CSV.

    python -m training.predict_test                       # -> reports/submission.csv
    kaggle competitions submit -c human-protein-atlas-image-classification \
        -f reports/submission.csv -m "MobileNetV2 4-channel"

Uses the exported model (backend/models/hpa_mobilenetv2.pt) with its validation-tuned
thresholds and 8-way dihedral TTA. Every HPA image has at least one label, so by default
an image with nothing above threshold gets its arg-max class (--no-min-one disables this).
This only affects the submission; the held-out test metrics in eval.json do not use it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import ROOT, load_config
from .dataset import HPADataset
from .model import load_checkpoint
from .train import make_loader, predict_probs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="backend/models/hpa_mobilenetv2.pt")
    ap.add_argument("--out", default="reports/submission.csv")
    ap.add_argument("--no-min-one", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config()
    raw = Path(cfg["paths"]["data_dir"])
    sub = pd.read_csv(raw / "sample_submission.csv", dtype={"Id": str})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_checkpoint(ROOT / args.checkpoint, map_location=device)
    model.to(device)
    ds = HPADataset(sub["Id"].tolist(), np.zeros((len(sub), 28), np.float32), meta["image_size"],
                    image_dir=raw / "test", mean=meta["mean"], std=meta["std"])
    loader = make_loader(ds, 64, False, int(cfg["data"]["num_workers"]), device)
    probs, _ = predict_probs(model, loader, device, tta=not args.no_tta)
    th = np.asarray(meta["thresholds"])
    pred = probs >= th
    if not args.no_min_one:
        empty = ~pred.any(1)
        pred[empty, probs[empty].argmax(1)] = True
        print(f"{int(empty.sum())} images had no class above threshold -> arg-max assigned")
    sub["Predicted"] = [" ".join(map(str, np.flatnonzero(r))) for r in pred]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"wrote {out} ({len(sub)} rows, {pred.sum(1).mean():.2f} labels/image)")


if __name__ == "__main__":
    main()
