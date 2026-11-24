"""Dataset preparation: validation, cache, duplicate detection, split, statistics.

    python -m training.prepare_data --mode dev

Steps
1. Read train.csv and keep ids whose four channel PNGs exist (partial downloads work).
2. Subsample for the selected mode (data_fraction / max_samples).
3. Decode every image once: validate it, resize into a uint8 memmap cache, record
   per-channel pixel sums and 64-bit difference hashes (dHash) of green and blue.
4. Group near-duplicates (green AND blue hash within `dedup_hamming` bits) with
   union-find so a duplicate pair can never straddle train/val/test.
5. Iterative multi-label stratified split at group level -> train / val / test.
6. Channel mean/std from the training split only; dataset statistics to reports/.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_config, real_data_available
from .constants import CHANNELS, CLASS_NAMES, NUM_CLASSES
from .dataset import ImageCache, available_ids, make_synthetic_dataset, parse_labels, read_labels, to_multi_hot
from .preprocess import load_sample, resize


def resolve_data_paths(cfg: dict) -> tuple[Path, Path, bool]:
    """(train_csv, image_dir, is_synthetic). Smoke mode falls back to synthetic data."""
    if real_data_available(cfg):
        return Path(cfg["paths"]["train_csv"]), Path(cfg["paths"]["image_dir"]), False
    if cfg["mode"] != "smoke":
        raise FileNotFoundError(
            f"Real data not found. Extract the Kaggle zip so that {cfg['paths']['train_csv']} and "
            f"{cfg['paths']['image_dir']}/<id>_<channel>.png exist (see data/README.md), "
            "or run with MODE=smoke to use synthetic data."
        )
    syn = Path(cfg["paths"]["synthetic_dir"])
    if not (syn / "train.csv").is_file():
        make_synthetic_dataset(syn, n=max(cfg["run"].get("max_samples") or 96, 48), size=128, seed=cfg["seed"])
    return syn / "train.csv", syn / "train", True


def subsample(df: pd.DataFrame, run: dict, seed: int) -> pd.DataFrame:
    n = len(df)
    frac = float(run.get("data_fraction") or 1.0)
    k = int(round(n * frac))
    if run.get("max_samples"):
        k = min(k, int(run["max_samples"]))
    if k >= n:
        return df.reset_index(drop=True)
    return df.sample(n=k, random_state=seed).sort_index().reset_index(drop=True)


def dhash(channel: np.ndarray) -> np.uint64:
    """64-bit difference hash of a 2-D uint8 image."""
    small = np.asarray(Image.fromarray(channel).resize((9, 8), Image.BOX), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def duplicate_groups(hashes: np.ndarray, max_dist: int, chunk: int = 512) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """hashes: [N, 2] uint64 (green, blue). Returns (group id per row, duplicate pairs)."""
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    g, b = hashes[:, 0], hashes[:, 1]
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        dg = np.bitwise_count(g[s:e, None] ^ g[None, :])
        db = np.bitwise_count(b[s:e, None] ^ b[None, :])
        ii, jj = np.nonzero((dg <= max_dist) & (db <= max_dist))
        for i, j in zip(ii + s, jj):
            if j > i:
                pairs.append((int(i), int(j), int(dg[i - s, j]), int(db[i - s, j])))
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    groups = np.array([find(i) for i in range(n)])
    return groups, pairs


def group_stratified_split(y: np.ndarray, groups: np.ndarray, val_frac: float, test_frac: float, seed: int) -> np.ndarray:
    """Return an array of 'train'/'val'/'test' with groups kept intact."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    uniq, inv = np.unique(groups, return_inverse=True)
    gy = np.zeros((len(uniq), y.shape[1]), dtype=np.int64)
    np.maximum.at(gy, inv, y.astype(np.int64))  # group label = union of member labels
    gidx = np.arange(len(uniq))

    split_g = np.full(len(uniq), "train", dtype=object)
    s1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    rest, test = next(s1.split(gidx, gy))
    split_g[test] = "test"
    s2 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=val_frac / (1 - test_frac), random_state=seed + 1)
    tr, va = next(s2.split(rest, gy[rest]))
    split_g[rest[va]] = "val"
    return split_g[inv]


def build_cache(ids: list[str], image_dir: Path, cache: ImageCache, workers: int = 8):
    """Decode all images once. Returns (hashes [N,2], sums [N,4], sumsq [N,4], native sizes)."""
    mm = cache.open("w+")
    n = len(ids)
    hashes = np.zeros((n, 2), dtype=np.uint64)
    sums = np.zeros((n, 4), dtype=np.float64)
    sumsq = np.zeros((n, 4), dtype=np.float64)
    sizes: dict[tuple[int, int], int] = {}

    def work(i):
        img = load_sample(image_dir, ids[i])  # validates the 4 channels
        return i, img.shape[:2], resize(img, cache.size)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done, (i, hw, small) in enumerate(ex.map(work, range(n)), 1):
            mm[i] = small
            f = small.astype(np.float64) / 255.0
            sums[i] = f.sum(axis=(0, 1))
            sumsq[i] = (f**2).sum(axis=(0, 1))
            hashes[i] = (dhash(small[..., 1]), dhash(small[..., 2]))
            sizes[hw] = sizes.get(hw, 0) + 1
            if done % 2000 == 0 or done == n:
                rate = done / (time.time() - t0)
                print(f"  cached {done}/{n} ({rate:.0f} img/s, eta {(n - done) / rate:.0f}s)", flush=True)
    mm.flush()
    return hashes, sums, sumsq, sizes


def label_stats(y: np.ndarray) -> dict:
    counts = y.sum(0).astype(int)
    card = y.sum(1).astype(int)
    co = (y.T @ y).astype(int)
    return {
        "n_images": int(len(y)),
        "class_counts": {CLASS_NAMES[k]: int(counts[k]) for k in range(NUM_CLASSES)},
        "class_prevalence": {CLASS_NAMES[k]: round(float(counts[k] / len(y)), 5) for k in range(NUM_CLASSES)},
        "labels_per_image": {str(k): int((card == k).sum()) for k in range(1, int(card.max()) + 1)},
        "mean_labels_per_image": round(float(card.mean()), 4),
        "imbalance_ratio_max_min": round(float(counts.max() / max(counts.min(), 1)), 1),
        "cooccurrence": co.tolist(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="rebuild cache even if present")
    args = ap.parse_args(argv)

    cfg = load_config(mode=args.mode)
    mode, run, seed = cfg["mode"], cfg["run"], cfg["seed"]
    csv_path, image_dir, synthetic = resolve_data_paths(cfg)
    print(f"[prepare] mode={mode} csv={csv_path} synthetic={synthetic}")

    df, _ = read_labels(csv_path)
    n_csv = len(df)
    have = available_ids(image_dir)
    df = df[df["Id"].isin(have)].reset_index(drop=True)
    print(f"[prepare] {n_csv} rows in csv, {len(df)} with all 4 channels on disk")
    if len(df) < 20:
        raise RuntimeError("Fewer than 20 complete samples available; cannot build a split.")
    df = subsample(df, run, seed)
    ids = df["Id"].tolist()
    y = np.stack([to_multi_hot(parse_labels(t)) for t in df["Target"]])
    print(f"[prepare] using {len(ids)} samples")

    splits_dir, cache_dir = Path(cfg["paths"]["splits_dir"]), Path(cfg["paths"]["cache_dir"])
    splits_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    size = int(run["image_size"])
    cache = ImageCache(cache_dir / f"{mode}_{size}.u8", len(ids), size)
    side_path = cache_dir / f"{mode}_{size}_meta.npz"

    reuse = (
        not args.force and Path(cache.path).is_file() and side_path.is_file()
        and list(np.load(side_path, allow_pickle=True)["ids"]) == ids
    )
    if reuse:
        print(f"[prepare] reusing cache {cache.path}")
        side = np.load(side_path, allow_pickle=True)
        hashes, sums, sumsq = side["hashes"], side["sums"], side["sumsq"]
        sizes = json.loads(str(side["sizes"]))
    else:
        print(f"[prepare] building cache {cache.path} ({len(ids)}x{size}x{size}x4 uint8 = "
              f"{len(ids) * size * size * 4 / 1e9:.2f} GB)")
        hashes, sums, sumsq, sizes_t = build_cache(ids, image_dir, cache, args.workers)
        sizes = {f"{w}x{h}": c for (h, w), c in sizes_t.items()}
        np.savez(side_path, ids=np.array(ids, dtype=object), hashes=hashes, sums=sums, sumsq=sumsq,
                 sizes=json.dumps(sizes))

    # ---- duplicates
    if cfg["data"]["dedup"]:
        groups, pairs = duplicate_groups(hashes, int(cfg["data"]["dedup_hamming"]))
    else:
        groups, pairs = np.arange(len(ids)), []
    n_groups = len(np.unique(groups))
    dup_rows = int(len(ids) - n_groups)
    label_conflicts = sum(1 for i, j, *_ in pairs if not np.array_equal(y[i], y[j]))
    print(f"[prepare] near-duplicate pairs: {len(pairs)}, rows merged into groups: {dup_rows}, "
          f"pairs with different labels: {label_conflicts}")
    pd.DataFrame(
        [{"id_a": ids[i], "id_b": ids[j], "hamming_green": a, "hamming_blue": b,
          "target_a": df["Target"][i], "target_b": df["Target"][j]} for i, j, a, b in pairs],
        columns=["id_a", "id_b", "hamming_green", "hamming_blue", "target_a", "target_b"],
    ).to_csv(splits_dir / f"{mode}_duplicates.csv", index=False)

    # ---- split
    split = group_stratified_split(y, groups, cfg["data"]["val_fraction"], cfg["data"]["test_fraction"], seed)
    out = pd.DataFrame({"Id": ids, "Target": df["Target"], "split": split, "group": groups, "cache_row": np.arange(len(ids))})
    out.to_csv(splits_dir / f"{mode}_splits.csv", index=False)

    # leakage check: no group spans two splits
    spans = out.groupby("group")["split"].nunique()
    assert int((spans > 1).sum()) == 0, "duplicate group crosses splits"

    # ---- channel statistics on the training split only
    tr = split == "train"
    npix = size * size * tr.sum()
    mean = sums[tr].sum(0) / npix
    std = np.sqrt(sumsq[tr].sum(0) / npix - mean**2)

    meta = {
        "mode": mode,
        "synthetic": synthetic,
        "image_size": size,
        "cache_path": cache.path,
        "n_samples": len(ids),
        "n_csv_rows": n_csv,
        "native_sizes": sizes,
        "channels": CHANNELS,
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
        "split_counts": {s: int((split == s).sum()) for s in ("train", "val", "test")},
        "duplicates": {"pairs": len(pairs), "rows_merged": dup_rows, "groups": int(n_groups),
                       "label_conflicts": label_conflicts, "hamming_threshold": cfg["data"]["dedup_hamming"]},
        "per_split_class_counts": {
            s: {CLASS_NAMES[k]: int(y[split == s, k].sum()) for k in range(NUM_CLASSES)} for s in ("train", "val", "test")
        },
    }
    (splits_dir / f"{mode}_meta.json").write_text(json.dumps(meta, indent=2))

    stats = {"mode": mode, "synthetic": synthetic, **label_stats(y), "native_sizes": sizes,
             "channel_mean": meta["mean"], "channel_std": meta["std"], "duplicates": meta["duplicates"],
             "split_counts": meta["split_counts"], "per_split_class_counts": meta["per_split_class_counts"]}
    rep = Path(cfg["paths"]["reports_dir"]) / "metrics"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"dataset_stats_{mode}.json").write_text(json.dumps(stats, indent=2))

    print(f"[prepare] splits: {meta['split_counts']}")
    print(f"[prepare] channel mean {meta['mean']} std {meta['std']}")
    missing = {s: [CLASS_NAMES[k] for k in range(NUM_CLASSES) if y[split == s, k].sum() == 0] for s in ("val", "test")}
    for s, m in missing.items():
        if m:
            print(f"[prepare] WARNING: {len(m)} classes have no positives in {s}: {m}")
    print(f"[prepare] wrote {splits_dir / f'{mode}_splits.csv'}")
    return meta


if __name__ == "__main__":
    main()
