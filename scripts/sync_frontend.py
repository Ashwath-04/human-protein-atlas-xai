"""Copy real evaluation results into the frontend (frontend/lib/data/results.json).

Run after training/evaluation. Before any real model exists the frontend shows
"pending" placeholders; numbers are never invented.

    python scripts/sync_frontend.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "backend" / "models"
OUT = ROOT / "frontend" / "lib" / "data" / "results.json"


def main():
    meta_p, eval_p = MODELS / "model_meta.json", MODELS / "eval.json"
    if not (meta_p.is_file() and eval_p.is_file()):
        result = {"status": "pending", "reason": "No exported model in backend/models yet. Run training first."}
    else:
        meta, ev = json.loads(meta_p.read_text()), json.loads(eval_p.read_text())
        stats_p = ROOT / "reports" / "metrics" / f"dataset_stats_{ev['mode']}.json"
        stats = json.loads(stats_p.read_text()) if stats_p.is_file() else None
        if stats:
            stats.pop("cooccurrence", None)
        result = {
            "status": "synthetic" if ev.get("synthetic_data") else "trained",
            "run_name": ev["run_name"],
            "mode": ev["mode"],
            "image_size": ev["image_size"],
            "tta": ev["tta"],
            "checkpoint_epoch": ev.get("checkpoint_epoch"),
            "selected_strategy": ev["selected_strategy"],
            "thresholds": ev["thresholds"],
            "split_counts": ev["split_counts"],
            "test": ev["test"],
            "val": ev["val"],
            "test_per_class": ev["test_per_class"],
            "history": ev.get("history", []),
            "train_config": meta.get("train_config", {}),
            "dataset": stats,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1))
    print(f"wrote {OUT} (status={result['status']})")


if __name__ == "__main__":
    main()
