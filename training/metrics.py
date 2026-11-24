"""Multi-label metrics and validation-only threshold optimization."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .constants import CLASS_NAMES


def _counts(y: np.ndarray, pred: np.ndarray):
    y, pred = y.astype(bool), pred.astype(bool)
    tp = (y & pred).sum(0)
    fp = (~y & pred).sum(0)
    fn = (y & ~pred).sum(0)
    tn = (~y & ~pred).sum(0)
    return tp, fp, fn, tn


def _f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def multilabel_metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None) -> dict:
    """All metrics for binary predictions `pred` [N, C] against targets `y` [N, C].

    Macro F1 averages all classes, with F1 = 0 for a class that has no positives and no
    predictions (sklearn's zero_division=0 convention, as used on the Kaggle leaderboard).
    `macro_f1_present` averages only classes with >= 1 positive in `y`.
    """
    tp, fp, fn, tn = _counts(y, pred)
    f1 = _f1(tp, fp, fn)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    support = y.sum(0).astype(int)
    present = support > 0

    TP, FP, FN = tp.sum(), fp.sum(), fn.sum()
    yb, pb = y.astype(bool), pred.astype(bool)
    inter = (yb & pb).sum(1)
    denom = yb.sum(1) + pb.sum(1)
    samples_f1 = np.where(denom > 0, 2 * inter / np.maximum(denom, 1), 1.0).mean()

    per_class = []
    for k in range(y.shape[1]):
        row = {
            "class_id": k, "class": CLASS_NAMES[k], "support": int(support[k]),
            "precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
            "tp": int(tp[k]), "fp": int(fp[k]), "fn": int(fn[k]), "tn": int(tn[k]),
        }
        if probs is not None and 0 < support[k] < len(y):
            row["roc_auc"] = float(roc_auc_score(y[:, k], probs[:, k]))
            row["average_precision"] = float(average_precision_score(y[:, k], probs[:, k]))
        per_class.append(row)

    out = {
        "n_samples": int(len(y)),
        "macro_f1": float(f1.mean()),
        "macro_f1_present": float(f1[present].mean()) if present.any() else 0.0,
        "n_classes_present": int(present.sum()),
        "micro_f1": float(2 * TP / max(2 * TP + FP + FN, 1)),
        "samples_f1": float(samples_f1),
        "macro_precision": float(prec.mean()),
        "macro_recall": float(rec.mean()),
        "micro_precision": float(TP / max(TP + FP, 1)),
        "micro_recall": float(TP / max(TP + FN, 1)),
        "exact_match_ratio": float((yb == pb).all(1).mean()),
        "hamming_loss": float((yb != pb).mean()),
        "per_class": per_class,
    }
    if probs is not None:
        aucs = [r["roc_auc"] for r in per_class if "roc_auc" in r]
        aps = [r["average_precision"] for r in per_class if "average_precision" in r]
        out["macro_roc_auc"] = float(np.mean(aucs)) if aucs else None
        out["macro_average_precision"] = float(np.mean(aps)) if aps else None
    return out


def threshold_grid(spec=(0.05, 0.95, 0.01)) -> np.ndarray:
    lo, hi, step = spec
    return np.round(np.arange(lo, hi + 1e-9, step), 4)


def f1_by_threshold(y: np.ndarray, probs: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Per-class F1 for every threshold: [G, C]."""
    yb = y.astype(bool)[None]
    pred = probs[None] >= grid[:, None, None]
    tp = (pred & yb).sum(1)
    fp = (pred & ~yb).sum(1)
    fn = (~pred & yb).sum(1)
    return _f1(tp, fp, fn)


def best_global_threshold(y: np.ndarray, probs: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    """Single threshold for all classes maximizing macro F1. Returns (t, macro_f1)."""
    macro = f1_by_threshold(y, probs, grid).mean(1)
    i = int(np.argmax(macro))
    return float(grid[i]), float(macro[i])


def best_per_class_thresholds(y: np.ndarray, probs: np.ndarray, grid: np.ndarray,
                              fallback: float, min_positives: int = 3) -> np.ndarray:
    """Per-class thresholds maximizing each class's F1.

    Classes with fewer than `min_positives` positives in the selection set get the
    `fallback` (global) threshold: tuning on 1-2 examples just memorizes them. Among
    tied optima the threshold closest to the fallback is chosen.
    """
    f1 = f1_by_threshold(y, probs, grid)
    pos = y.sum(0)
    th = np.full(y.shape[1], fallback, dtype=np.float64)
    for k in range(y.shape[1]):
        if pos[k] < min_positives:
            continue
        best = f1[:, k].max()
        cands = grid[np.isclose(f1[:, k], best)]
        th[k] = float(cands[np.argmin(np.abs(cands - fallback))])
    return th
