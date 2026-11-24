import numpy as np

from training.metrics import (best_global_threshold, best_per_class_thresholds, multilabel_metrics,
                              threshold_grid)
from training.prepare_data import dhash, duplicate_groups, group_stratified_split


def test_metrics_perfect_and_empty_class():
    y = np.zeros((4, 28))
    y[[0, 1], 0] = 1
    y[[2, 3], 1] = 1
    m = multilabel_metrics(y, y.copy())
    assert m["micro_f1"] == 1.0 and m["exact_match_ratio"] == 1.0
    # 26 classes with no positives count as F1=0 in macro, but not in macro_f1_present
    assert np.isclose(m["macro_f1"], 2 / 28) and m["macro_f1_present"] == 1.0
    assert m["n_classes_present"] == 2


def test_metrics_counts():
    y = np.array([[1, 0], [1, 1], [0, 1]])
    p = np.array([[1, 1], [0, 1], [0, 1]])
    m = multilabel_metrics(np.pad(y, ((0, 0), (0, 26))), np.pad(p, ((0, 0), (0, 26))))
    c0 = m["per_class"][0]
    assert (c0["tp"], c0["fp"], c0["fn"]) == (1, 0, 1) and np.isclose(c0["f1"], 2 / 3)


def test_threshold_selection_finds_separating_threshold():
    rng = np.random.default_rng(0)
    y = (rng.random((400, 28)) < 0.2).astype(float)
    # class k is perfectly separable at threshold ~ 0.1 + 0.02k
    t_true = 0.1 + 0.02 * np.arange(28)
    probs = np.where(y == 1, t_true + 0.05, t_true - 0.05)
    grid = threshold_grid((0.05, 0.95, 0.01))
    t_g, f_g = best_global_threshold(y, probs, grid)
    th = best_per_class_thresholds(y, probs, grid, fallback=t_g)
    per = multilabel_metrics(y, probs >= th)["macro_f1"]
    assert per == 1.0 and per >= f_g


def test_per_class_threshold_falls_back_for_rare_classes():
    y = np.zeros((50, 28))
    y[0, 3] = 1  # one positive only
    probs = np.full((50, 28), 0.3)
    th = best_per_class_thresholds(y, probs, threshold_grid((0.05, 0.95, 0.05)), fallback=0.42)
    assert th[3] == 0.42


def test_dhash_detects_near_duplicates():
    rng = np.random.default_rng(1)
    a = (rng.random((64, 64)) * 255).astype(np.uint8)
    noisy = np.clip(a.astype(int) + rng.integers(-3, 4, a.shape), 0, 255).astype(np.uint8)
    other = (rng.random((64, 64)) * 255).astype(np.uint8)
    h = np.array([[dhash(a), dhash(a)], [dhash(noisy), dhash(noisy)], [dhash(other), dhash(other)]], dtype=np.uint64)
    groups, pairs = duplicate_groups(h, max_dist=6)
    assert groups[0] == groups[1] != groups[2]
    assert len(pairs) == 1


def test_group_split_has_no_leakage():
    rng = np.random.default_rng(2)
    n = 300
    y = (rng.random((n, 28)) < 0.15).astype(int)
    y[np.arange(n), rng.integers(0, 28, n)] = 1
    groups = np.arange(n)
    groups[1::10] = groups[0::10]  # pairs of duplicates
    split = group_stratified_split(y, groups, 0.15, 0.15, seed=0)
    for g in np.unique(groups):
        assert len(set(split[groups == g])) == 1
    frac = {s: (split == s).mean() for s in ("train", "val", "test")}
    assert 0.6 < frac["train"] < 0.8 and 0.1 < frac["val"] < 0.2 and 0.1 < frac["test"] < 0.2
