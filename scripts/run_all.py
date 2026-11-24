"""Run the whole pipeline for one mode and archive the results.

    python scripts/run_all.py --mode full --compare-losses      # loss study + final model + everything
    python scripts/run_all.py --mode full                       # final model with configured loss
    python scripts/run_all.py --mode full --resume              # continue after a crash / sleep

Steps: prepare -> [loss comparison on validation] -> train -> evaluate/export -> Grad-CAM
-> frontend samples + results -> executed notebooks -> Kaggle submission -> archive to runs/.
Every training step supports --resume, and completed comparison runs are skipped on rerun.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LOSSES = ("bce", "weighted_bce", "focal")


def sh(*args, env=None):
    print("\n$", " ".join(map(str, args)), flush=True)
    subprocess.run(list(map(str, args)), cwd=ROOT, check=True, env=env)


def best_val(run_name: str) -> float | None:
    p = ROOT / "checkpoints" / run_name / "history.json"
    if not p.is_file():
        return None
    return max(h["val_macro_f1@best_global"] for h in json.loads(p.read_text()))


def compare_losses(mode: str, epochs: int, env: dict) -> str:
    """Short runs per loss on the same split; winner = best VALIDATION macro F1 (test untouched)."""
    results = {}
    for loss in LOSSES:
        run = f"cmp_{loss}"
        hist = ROOT / "checkpoints" / run / "history.json"
        done = hist.is_file() and len(json.loads(hist.read_text())) >= epochs
        if not done:
            sh(PY, "-m", "training.train", "--mode", mode, "--loss", loss, "--run-name", run, "--no-eval", "--resume",
               env={**env, "EPOCHS": str(epochs)})
        results[loss] = best_val(run)
    summary = {"epochs": epochs, "metric": "val macro F1 @ best global threshold (no TTA)", "results": results,
               "selected": max(results, key=lambda k: results[k])}
    (ROOT / "reports" / "metrics").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "metrics" / "loss_comparison.json").write_text(json.dumps(summary, indent=2))
    print("\n[loss comparison]", json.dumps(summary, indent=2))
    return summary["selected"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="dev", choices=["smoke", "dev", "full", "hires"])
    ap.add_argument("--compare-losses", action="store_true")
    ap.add_argument("--compare-epochs", type=int, default=6)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="reuse the exported model")
    ap.add_argument("--skip-notebooks", action="store_true")
    args = ap.parse_args()
    env = {**os.environ, "MODE": args.mode, "PYTHONUNBUFFERED": "1"}

    if not args.skip_train:
        sh(PY, "-m", "training.prepare_data", "--mode", args.mode, env=env)
        if args.compare_losses:
            env["LOSS"] = compare_losses(args.mode, args.compare_epochs, env)
        train_cmd = [PY, "-m", "training.train", "--mode", args.mode]
        if args.resume:
            train_cmd.append("--resume")
        sh(*train_cmd, env=env)
    if args.mode == "smoke":
        print("smoke mode: model not exported to backend/models (use evaluate --export to force).")
        return
    sh(PY, "-m", "training.gradcam", "--mode", args.mode, "--n", "8", env=env)
    sh(PY, "scripts/export_samples.py", "--mode", args.mode, "--n", "6", env=env)
    sh(PY, "scripts/sync_frontend.py", env=env)
    if not args.skip_notebooks:
        sh(PY, "notebooks/build_notebooks.py")
        sh(PY, "-m", "ipykernel", "install", "--sys-prefix", "--name", "hpa-xai")
        sh(PY, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
           "--ExecutePreprocessor.kernel_name=hpa-xai", "--ExecutePreprocessor.timeout=1800",
           "notebooks/01_eda.ipynb", "notebooks/02_results.ipynb", env=env)
    if (ROOT / "data" / "raw" / "sample_submission.csv").is_file() and (ROOT / "data" / "raw" / "test").is_dir():
        sh(PY, "-m", "training.predict_test", env=env)
    sh(PY, "scripts/archive_run.py", "--label", f"{args.mode}_{env.get('LOSS', 'cfg')}")
    print("\nDone. Metrics: backend/models/eval.json · figures: reports/figures/ · archived under runs/.")


if __name__ == "__main__":
    main()
