"""Generate notebooks/01_eda.ipynb and 02_results.ipynb.

    python notebooks/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_results.ipynb

Both notebooks read the MODE environment variable (default: full, falling back to dev).
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

SETUP = r'''import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from training.constants import CLASS_NAMES, CHANNELS, CHANNEL_DESCRIPTIONS
from training.config import load_config

def pick_mode():
    if os.environ.get("MODE"):
        return os.environ["MODE"]
    for m in ("full", "dev", "smoke"):
        if (ROOT / "data" / "splits" / f"{m}_splits.csv").is_file():
            return m
    return "dev"

MODE = pick_mode()
cfg = load_config(mode=MODE)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
print("mode:", MODE)'''


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def eda():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 01 · Exploratory data analysis: HPA Image Classification\n\n"
           "Label structure, imbalance, co-occurrence, the four channels, image sizes and near-duplicates. "
           "Run `python -m training.prepare_data --mode <mode>` first (it computes splits, statistics and duplicate groups)."),
        code(SETUP),
        md("## Labels"),
        code(r'''from training.dataset import read_labels
from training.prepare_data import resolve_data_paths
csv_path, image_dir, synthetic = resolve_data_paths(cfg)
df, Y = read_labels(csv_path)
print(f"{len(df):,} labelled images in {csv_path.name} (synthetic={synthetic})")
counts = pd.Series(Y.sum(0).astype(int), index=CLASS_NAMES).sort_values(ascending=False)
card = Y.sum(1).astype(int)
summary = pd.DataFrame({"count": counts, "prevalence_%": (counts / len(df) * 100).round(3)})
summary'''),
        code(r'''fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(counts.index[::-1], counts.values[::-1], color=BLUE)
ax.set_xscale("log"); ax.set_xlabel("images containing the class (log scale)")
ax.set_title("Class frequency: imbalance spans three orders of magnitude", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "reports/figures/eda_class_frequency.png", dpi=150); plt.show()
print(f"most / least frequent: {counts.max() / counts.min():.0f}x")'''),
        code(r'''vc = pd.Series(card).value_counts().sort_index()
print("labels per image:", vc.to_dict(), f"mean {card.mean():.2f}")
fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(vc.index.astype(str), vc.values, color=BLUE); ax.set_xlabel("labels per image"); ax.set_ylabel("images")
ax.set_title("Most images have 1-2 labels: this is genuinely multi-label", loc="left", fontsize=10)
plt.tight_layout(); plt.show()'''),
        md("## Co-occurrence\nConditional probability P(column | row): how often a class appears given another is present."),
        code(r'''co = Y.T @ Y
cond = co / np.maximum(np.diag(co)[:, None], 1)
np.fill_diagonal(cond, np.nan)
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(cond, cmap="Blues", vmin=0, vmax=np.nanpercentile(cond, 99))
ax.set_xticks(range(28), CLASS_NAMES, rotation=90, fontsize=7); ax.set_yticks(range(28), CLASS_NAMES, fontsize=7)
plt.colorbar(im, fraction=0.04, label="P(col | row)"); ax.set_title("Label co-occurrence", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "reports/figures/eda_cooccurrence.png", dpi=150); plt.show()
pairs = [(CLASS_NAMES[i], CLASS_NAMES[j], int(co[i, j])) for i in range(28) for j in range(i + 1, 28)]
pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:10], columns=["class A", "class B", "images with both"])'''),
        md("## The four channels\nEach field of view is four separate grayscale stains. Only green carries the protein whose "
           "location is being classified; red, blue and yellow are landmarks that tell the model where the nucleus, "
           "microtubules and ER are."),
        code(r'''from training.preprocess import load_sample, composite_rgb, colorize_channel
rng = np.random.default_rng(0)
ids = df["Id"].sample(3, random_state=1).tolist()
fig, axes = plt.subplots(len(ids), 5, figsize=(13, 2.8 * len(ids)))
for r, uid in enumerate(ids):
    img = load_sample(image_dir, uid)
    axes[r, 0].imshow(composite_rgb(img)); axes[r, 0].set_title("composite", fontsize=8)
    for i, c in enumerate(CHANNELS):
        axes[r, i + 1].imshow(colorize_channel(img[..., i], c)); axes[r, i + 1].set_title(f"{c}: {CHANNEL_DESCRIPTIONS[c].split(' (')[0]}", fontsize=8)
    labels = [CLASS_NAMES[int(k)] for k in df.loc[df.Id == uid, "Target"].iloc[0].split()]
    axes[r, 0].set_ylabel("\n".join(labels), fontsize=7, rotation=0, ha="right", va="center")
for a in axes.flat: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(ROOT / "reports/figures/eda_channels.png", dpi=130); plt.show()'''),
        md("## Prepared split: sizes, channel statistics, duplicates"),
        code(r'''meta = json.loads((ROOT / "data/splits" / f"{MODE}_meta.json").read_text())
print("native image sizes:", meta["native_sizes"])
print("split:", meta["split_counts"])
print("channel mean (train):", dict(zip(CHANNELS, meta["mean"])))
print("channel std  (train):", dict(zip(CHANNELS, meta["std"])))
print("duplicates:", meta["duplicates"])
pd.DataFrame(meta["per_split_class_counts"])'''),
        code(r'''dups = pd.read_csv(ROOT / "data/splits" / f"{MODE}_duplicates.csv")
print(f"{len(dups)} near-duplicate pairs (green AND blue dHash within {meta['duplicates']['hamming_threshold']} bits)")
if len(dups):
    show = dups.head(3)
    fig, axes = plt.subplots(len(show), 2, figsize=(6, 3 * len(show)), squeeze=False)
    for r, row in enumerate(show.itertuples()):
        for c, uid in enumerate((row.id_a, row.id_b)):
            axes[r, c].imshow(composite_rgb(load_sample(image_dir, uid))); axes[r, c].set_title(uid[:18], fontsize=7); axes[r, c].axis("off")
    plt.tight_layout(); plt.show()
dups.head(10)'''),
    ]
    return nb


def results():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 02 · Results: metrics, thresholds, per-class behaviour, Grad-CAM\n\n"
           "Reads the exported evaluation (`backend/models/eval.json`) and the saved validation/test probabilities. "
           "Thresholds were selected on validation only; test numbers are reported once."),
        code(SETUP),
        code(r'''ev = json.loads((ROOT / "backend/models/eval.json").read_text())
run = ev["run_name"]
print(f"run {run}: mode={ev['mode']} size={ev['image_size']} tta={ev['tta']} best epoch={ev['checkpoint_epoch']} synthetic={ev['synthetic_data']}")
print("split:", ev["split_counts"], "| selected strategy:", ev["selected_strategy"], "| global t:", ev["thresholds"]["global"])
pd.DataFrame(ev["test"]).T[["macro_f1", "macro_f1_present", "micro_f1", "samples_f1", "exact_match_ratio", "hamming_loss", "macro_roc_auc"]].round(4)'''),
        md("### Validation vs test\nThe gap shows how optimistic threshold tuning is when it is scored on the same data it was tuned on."),
        code(r'''pd.DataFrame({s: {"val macro F1": ev["val"][s]["macro_f1"], "test macro F1": ev["test"][s]["macro_f1"]} for s in ev["test"]}).T.round(4)'''),
        md("## Per-class results"),
        code(r'''pc = pd.DataFrame(ev["test_per_class"]).set_index("class")
pc["threshold"] = pd.Series(ev["thresholds"]["per_class"])
pc.sort_values("f1", ascending=False)[["support", "precision", "recall", "f1", "roc_auc", "average_precision", "threshold"]].round(3)'''),
        code(r'''fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(pc["support"], pc["f1"], color=BLUE, s=30)
for name, r in pc.iterrows():
    if r["support"] < 10 or r["f1"] < 0.3:
        ax.annotate(name, (r["support"], r["f1"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xscale("symlog"); ax.set_xlabel("test positives (symlog)"); ax.set_ylabel("F1")
ax.set_title("Rare classes drive macro F1 down", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "reports/figures/f1_vs_support.png", dpi=150); plt.show()
print("Spearman(support, F1) =", round(pc[["support", "f1"]].corr(method="spearman").iloc[0, 1], 3))'''),
        md("## Threshold sweep on validation"),
        code(r'''from training.metrics import f1_by_threshold, threshold_grid
pred = np.load(ROOT / "reports/metrics" / f"predictions_{run}.npz")
grid = threshold_grid((0.05, 0.95, 0.01))
macro_val = f1_by_threshold(pred["val_y"], pred["val_probs"], grid).mean(1)
macro_test = f1_by_threshold(pred["test_y"], pred["test_probs"], grid).mean(1)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(grid, macro_val, color=BLUE, lw=2, label="validation"); ax.plot(grid, macro_test, color=ORANGE, lw=2, label="test")
ax.axvline(ev["thresholds"]["global"], color="#52514e", lw=1); ax.axvline(0.5, color="#c3c2b7", lw=1)
ax.set_xlabel("global threshold"); ax.set_ylabel("macro F1"); ax.legend(frameon=False)
ax.set_title("Macro F1 vs a single global threshold", loc="left")
plt.tight_layout(); plt.savefig(ROOT / "reports/figures/threshold_sweep.png", dpi=150); plt.show()'''),
        md("## Figures from evaluate.py"),
        code(r'''from IPython.display import Image, display
for name in ("threshold_comparison", "per_class_f1", "per_class_outcomes", "training_curves"):
    p = ROOT / "reports/figures" / f"{name}_{run}.png"
    if p.is_file(): display(Image(filename=str(p)))'''),
        md("## Grad-CAM examples\nGenerated by `python -m training.gradcam`. Each panel shows where the model's evidence for "
           "one class sits. It does not show biological causality."),
        code(r'''for p in sorted((ROOT / "reports/figures/gradcam").glob("*.png"))[:8]:
    display(Image(filename=str(p)))'''),
    ]
    return nb


if __name__ == "__main__":
    for name, nb in (("01_eda.ipynb", eda()), ("02_results.ipynb", results())):
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, HERE / name)
        print("wrote", HERE / name)
