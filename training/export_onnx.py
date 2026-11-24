"""Optional: export the served model to ONNX and check parity with PyTorch.

    python -m training.export_onnx --checkpoint backend/models/hpa_mobilenetv2.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .config import ROOT
from .model import load_checkpoint


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="backend/models/hpa_mobilenetv2.pt")
    ap.add_argument("--out", default="backend/models/hpa_mobilenetv2.onnx")
    args = ap.parse_args(argv)
    model, meta = load_checkpoint(ROOT / args.checkpoint)
    size = meta["image_size"]
    x = torch.randn(1, 4, size, size)
    out = ROOT / args.out
    torch.onnx.export(model, x, out, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    t0 = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"image": x.numpy()})
    ort_ms = (time.perf_counter() - t0) / 20 * 1000
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(20):
            model(x)
    pt_ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"exported {out} ({out.stat().st_size / 1e6:.1f} MB); max |logit diff| = {diff:.2e}; "
          f"CPU latency @ {size}px: onnxruntime {ort_ms:.1f} ms, torch {pt_ms:.1f} ms")


if __name__ == "__main__":
    main()
