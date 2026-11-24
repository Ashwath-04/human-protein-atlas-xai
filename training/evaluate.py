"""Evaluate a checkpoint: threshold selection on val, honest metrics on held-out test.

    python -m training.evaluate --mode dev --checkpoint checkpoints/dev_bce_224/best.pt

Threshold strategies compared (all selected on the validation split only):
  fixed_0.5     the naive default
  global        one threshold for every class, maximizing val macro F1
  per_class     one threshold per class maximizing that class's val F1
                (classes with < 3 val positives fall back to the global threshold)

The test split is used once, for reporting. The best model + chosen thresholds are
exported to backend/models/ for the inference API.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import ROOT, load_config
from .constants import CLASS_NAMES, NUM_CLASSES
from .metrics import (best_global_threshold, best_per_class_thresholds, multilabel_metrics,
                      threshold_grid)
from .model import load_checkpoint, save_checkpoint, write_meta_json

# Palette (validated categorical slots 1-3, neutral ink).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ_BLUE = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

MODEL_FILENAME = "hpa_mobilenetv2.pt"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_per_class_f1(per_class: list[dict], title: str, path: Path):
    order = sorted(per_class, key=lambda r: r["f1"])
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    names = [f"{r['class']} (n={r['support']})" for r in order]
    ax.barh(names, [r["f1"] for r in order], color=BLUE, height=0.72)
    for i, r in enumerate(order):
        ax.text(r["f1"] + 0.01, i, f"{r['f1']:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 (test split)", color=INK2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_threshold_comparison(results: dict, path: Path):
    strategies = list(results)
    metrics = ["macro_f1", "micro_f1", "samples_f1"]
    labels = ["Macro F1", "Micro F1", "Samples F1"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.26
    for j, (s, color) in enumerate(zip(strategies, [BLUE, ORANGE, AQUA])):
        vals = [results[s][m] for m in metrics]
        xs = np.arange(len(metrics)) + (j - 1) * w
        ax.bar(xs, vals, width=w - 0.03, color=color, label=s.replace("_", " "))
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(np.arange(len(metrics)), labels)
    ax.set_ylim(0, 1)
    ax.set_title("Test-set metrics by threshold strategy (thresholds chosen on validation)", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_table(per_class: list[dict], path: Path):
    """Per-class one-vs-rest outcome rates: recall (TP/P), miss rate (FN/P), FP per positive."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
    rows = [r for r in per_class]
    data = np.array([[r["tp"] / max(r["support"], 1), r["fn"] / max(r["support"], 1),
                      r["fp"] / max(r["support"], 1), r["precision"]] for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 9))
    ax.imshow(np.clip(data, 0, 1), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    cols = ["TP / pos\n(recall)", "FN / pos\n(miss rate)", "FP / pos", "Precision"]
    ax.set_xticks(range(4), cols, fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows)), [f"{r['class']} ({r['tp']}/{r['support']})" for r in rows], fontsize=7, color=INK2)
    for i in range(len(rows)):
        for j in range(4):
            v = data[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if min(v, 1) > 0.55 else INK)
    ax.set_title("Per-class outcomes on test (one-vs-rest)", loc="left", fontsize=10, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history: list[dict], path: Path):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(ep, [h["train_loss"] for h in history], color=BLUE, lw=2, marker="o", ms=4, label="train loss")
    axes[0].plot(ep, [h["val_bce"] for h in history], color=ORANGE, lw=2, marker="o", ms=4, label="val BCE")
    axes[0].set_title("Loss", loc="left", fontsize=10, color=INK)
    axes[1].plot(ep, [h["val_macro_f1@0.5"] for h in history], color=BLUE, lw=2, marker="o", ms=4, label="val macro F1 @0.5")
    axes[1].plot(ep, [h["val_macro_f1@best_global"] for h in history], color=ORANGE, lw=2, marker="o", ms=4,
                 label="val macro F1 @best global t")
    axes[1].set_title("Validation macro F1", loc="left", fontsize=10, color=INK)
    for ax in axes:
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_xlabel("epoch", fontsize=8, color=INK2)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(m: dict) -> dict:
    keys = ["macro_f1", "macro_f1_present", "n_classes_present", "micro_f1", "samples_f1", "macro_precision",
            "macro_recall", "micro_precision", "micro_recall", "exact_match_ratio", "hamming_loss",
            "macro_roc_auc", "macro_average_precision", "n_samples"]
    return {k: m.get(k) for k in keys}


def evaluate(cfg: dict, checkpoint: str | Path, run_name: str | None = None, export: bool | None = None) -> dict:
    from .train import load_prepared, make_datasets, make_loader, predict_probs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_checkpoint(checkpoint, map_location=device)
    model = model.to(device)
    df, data_meta = load_prepared(cfg)
    ds = make_datasets(cfg, df, data_meta, train_augment=False)
    nw, bs = int(cfg["data"]["num_workers"]), int(cfg["run"]["batch_size"]) * 2
    tta = bool(cfg["eval"]["tta"])
    amp = bool(cfg["train"]["amp"])

    pv, yv = predict_probs(model, make_loader(ds["val"], bs, False, nw, device), device, tta=tta, amp=amp)
    pt, yt = predict_probs(model, make_loader(ds["test"], bs, False, nw, device), device, tta=tta, amp=amp)

    grid = threshold_grid(cfg["eval"]["threshold_grid"])
    t_global, _ = best_global_threshold(yv, pv, grid)
    t_class = best_per_class_thresholds(yv, pv, grid, fallback=t_global)
    strategies = {
        "fixed_0.5": np.full(NUM_CLASSES, 0.5),
        "global": np.full(NUM_CLASSES, t_global),
        "per_class": t_class,
    }
    test_full = {s: multilabel_metrics(yt, pt >= th, pt) for s, th in strategies.items()}
    val_full = {s: multilabel_metrics(yv, pv >= th, pv) for s, th in strategies.items()}
    best_strategy = max(("global", "per_class"), key=lambda s: val_full[s]["macro_f1"])

    run_name = run_name or Path(checkpoint).parent.name
    out = {
        "run_name": run_name,
        "mode": cfg["mode"],
        "synthetic_data": bool(data_meta.get("synthetic")),
        "image_size": int(meta["image_size"]),
        "tta": tta,
        "checkpoint_epoch": meta.get("epoch"),
        "split_counts": data_meta["split_counts"],
        "thresholds": {"global": t_global, "per_class": {CLASS_NAMES[k]: float(t_class[k]) for k in range(NUM_CLASSES)}},
        "selected_strategy": best_strategy,
        "selection_note": "Strategy chosen by validation macro F1; test metrics reported once.",
        "test": {s: summarize(m) for s, m in test_full.items()},
        "val": {s: summarize(m) for s, m in val_full.items()},
        "test_per_class": test_full[best_strategy]["per_class"],
        "test_per_class_fixed_0.5": test_full["fixed_0.5"]["per_class"],
    }

    hist_p = Path(checkpoint).parent / "history.json"
    history = json.loads(hist_p.read_text()) if hist_p.is_file() else []
    out["history"] = history

    rep = Path(cfg["paths"]["reports_dir"])
    figs, mets = rep / "figures", rep / "metrics"
    figs.mkdir(parents=True, exist_ok=True)
    mets.mkdir(parents=True, exist_ok=True)
    (mets / f"eval_{run_name}.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(out["test_per_class"]).to_csv(mets / f"per_class_{run_name}.csv", index=False)
    np.savez_compressed(mets / f"predictions_{run_name}.npz", val_probs=pv, val_y=yv, test_probs=pt, test_y=yt,
                        val_ids=np.array(ds["val"].ids), test_ids=np.array(ds["test"].ids))

    sel = test_full[best_strategy]
    plot_per_class_f1(sel["per_class"], f"Per-class F1, test, {best_strategy.replace('_', '-')} thresholds "
                                        f"(macro F1 {sel['macro_f1']:.3f})", figs / f"per_class_f1_{run_name}.png")
    plot_threshold_comparison({s: test_full[s] for s in strategies}, figs / f"threshold_comparison_{run_name}.png")
    plot_confusion_table(sel["per_class"], figs / f"per_class_outcomes_{run_name}.png")
    if history:
        plot_history(history, figs / f"training_curves_{run_name}.png")

    print(f"[eval] run={run_name} tta={tta} global t={t_global:.2f}; selected={best_strategy}")
    for s in strategies:
        m = test_full[s]
        print(f"[eval]   test {s:10s} macroF1 {m['macro_f1']:.4f}  microF1 {m['micro_f1']:.4f}  "
              f"samplesF1 {m['samples_f1']:.4f}  exact {m['exact_match_ratio']:.4f}")

    export = (cfg["mode"] != "smoke") if export is None else export
    if export:
        export_model(model, meta, out, cfg)
    return out


def export_model(model, meta: dict, result: dict, cfg: dict) -> Path:
    """Write the served model (weights + thresholds + metadata) to backend/models/."""
    model_dir = Path(cfg["paths"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    strat = result["selected_strategy"]
    th = [result["thresholds"]["per_class"][c] for c in CLASS_NAMES] if strat == "per_class" \
        else [result["thresholds"]["global"]] * NUM_CLASSES
    served = {
        **meta,
        "thresholds": th,
        "threshold_strategy": strat,
        "global_threshold": result["thresholds"]["global"],
        "test_metrics": result["test"][strat],
        "test_metrics_fixed_0.5": result["test"]["fixed_0.5"],
        "split_counts": result["split_counts"],
    }
    path = model_dir / MODEL_FILENAME
    save_checkpoint(path, model.cpu().float(), served)
    write_meta_json(model_dir / "model_meta.json", {k: v for k, v in served.items()})
    shutil.copy(Path(cfg["paths"]["reports_dir"]) / "metrics" / f"eval_{result['run_name']}.json", model_dir / "eval.json")
    print(f"[eval] exported model -> {path}")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--export", action=argparse.BooleanOptionalAction, default=None,
                    help="export to backend/models (default: yes unless smoke mode)")
    args = ap.parse_args(argv)
    cfg = load_config(mode=args.mode)
    ckpt = Path(args.checkpoint)
    evaluate(cfg, ckpt if ckpt.is_absolute() else ROOT / ckpt, args.run_name, args.export)


if __name__ == "__main__":
    main()
