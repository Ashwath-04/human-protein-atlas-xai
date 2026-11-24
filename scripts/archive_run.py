"""Snapshot the current results into runs/<timestamp>_<label>/ so later runs never overwrite them.

    python scripts/archive_run.py --label interrupted

Copies: backend/models/* (served model + eval), reports/metrics, reports/figures,
reports/logs/*.log, per-run histories and best checkpoints from checkpoints/, the data split
metadata, and configs/config.yaml. runs/ is git-ignored except for small JSON/CSV/PNG
files you choose to commit.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def archive(label: str) -> Path:
    out = ROOT / "runs" / f"{datetime.now():%Y-%m-%d_%H%M}_{label}"
    out.mkdir(parents=True, exist_ok=False)

    def copy_tree(src: Path, dst: Path, pattern: str = "*"):
        if not src.exists():
            return
        for f in src.rglob(pattern):
            if f.is_file() and f.name != ".gitkeep":
                target = dst / f.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)

    copy_tree(ROOT / "backend" / "models", out / "model")
    copy_tree(ROOT / "reports" / "metrics", out / "metrics")
    copy_tree(ROOT / "reports" / "figures", out / "figures")
    for log in (ROOT / "reports" / "logs").glob("*.log"):
        (out / "logs").mkdir(exist_ok=True)
        shutil.copy2(log, out / "logs" / log.name)
    for run_dir in (ROOT / "checkpoints").glob("*"):
        for name in ("history.json", "best.pt"):
            if (run_dir / name).is_file():
                (out / "checkpoints" / run_dir.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(run_dir / name, out / "checkpoints" / run_dir.name / name)
    copy_tree(ROOT / "data" / "splits", out / "splits", "*.json")
    shutil.copy2(ROOT / "configs" / "config.yaml", out / "config.yaml")
    if (ROOT / "reports" / "submission.csv").is_file():
        shutil.copy2(ROOT / "reports" / "submission.csv", out / "submission.csv")
    n = sum(1 for f in out.rglob("*") if f.is_file())
    print(f"archived {n} files -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    archive(ap.parse_args().label)
