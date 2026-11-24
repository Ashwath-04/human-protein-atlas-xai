# Human Protein Atlas Image Classification with Explainable AI

Multi-label protein localization on **4-channel confocal microscopy** from the Human
Protein Atlas. A 4-channel **MobileNetV2** predicts which of **28 subcellular
compartments** a protein occupies. Thresholds are tuned per class on validation data,
**Grad-CAM** shows which regions drove each prediction, and the model is served by a
CPU **FastAPI** backend behind a **Next.js** site deployable to **Vercel**.

> **Measured result (held-out test split, 4,636 images): macro F1 = 0.571**, micro F1 = 0.719,
> macro ROC AUC = 0.949 (retrained model, focal loss). Earlier weighted-BCE runs gave 0.557 / 0.565 / 0.558.

## Results at a glance

<table>
<tr><td width="50%"><img src="reports/figures/per_class_f1_full_focal_224.png" alt="Per-class F1 on the test split (28 classes)"><br><sub>Per-class F1 on the test split (28 classes)</sub></td><td width="50%"><img src="reports/figures/training_curves_full_focal_224.png" alt="Training curves (served model)"><br><sub>Training curves (served model)</sub></td></tr>
<tr><td width="50%"><img src="reports/figures/gradcam/gradcam_43bd40fa-bbc3-11e8-b2bc-ac1f6b6435d0.png" alt="Grad-CAM + gradient x input explanation"><br><sub>Grad-CAM + gradient x input explanation</sub></td><td width="50%"><img src="reports/figures/threshold_comparison_full_focal_224.png" alt="Fixed vs global vs per-class thresholds"><br><sub>Fixed vs global vs per-class thresholds</sub></td></tr>
</table>

All figures are in [`reports/figures/`](reports/figures/). Logs: [`reports/logs/`](reports/logs/) (the retrain of the served model in `run_all_full_v002.log`, the three earlier weighted-BCE runs, and a re-evaluation of the run-3 checkpoint that reproduced its saved metrics).

---

## Contents
1. [Problem](#1-problem) · 2. [Dataset](#2-dataset) · 3. [Biological context](#3-biological-context) ·
4. [4-channel pipeline](#4-4-channel-pipeline) · 5. [Model](#5-model) · 6. [Training](#6-training) ·
7. [Evaluation](#7-evaluation) · 8. [Grad-CAM](#8-grad-cam) · 9. [Results](#9-results) ·
10. [Architecture](#10-architecture) · 11. [API](#11-api) · 12. [Deployment](#12-deployment) ·
13. [Quick start / reproducibility](#13-quick-start--reproducibility) · 14. [Project structure](#14-project-structure) ·
15. [Limitations](#15-limitations)

## 1. Problem

Given one field of view of human cells imaged in four fluorescent channels, predict
**every** compartment where the protein in the green channel localizes. A protein can
sit in several compartments at once (e.g. *Nucleoplasm* + *Cytosol*), so this is
**multi-label** classification: 28 independent yes/no decisions, not one softmax choice.

- Output: 28 sigmoid probabilities → per-class thresholds → a set of labels.
- Loss: `BCEWithLogitsLoss` (weighted BCE and focal loss available as options).
- Primary metric: **macro F1**, which weights rare compartments equal to common ones.

## 2. Dataset

| | |
|---|---|
| Source | Kaggle competition [Human Protein Atlas Image Classification](https://www.kaggle.com/competitions/human-protein-atlas-image-classification) (2018) |
| Training images | 31,072 fields of view × 4 PNG channels (512×512, 8-bit) |
| Labels | `train.csv`: `Id, Target` with space-separated class ids 0–27 |
| Kaggle test set | labels hidden, so **not used**; this project holds out its own test split |
| Size | about 19 GB for the full competition download |
| License | Images © Human Protein Atlas, proteinatlas.org (CC BY-SA); competition rules apply |

Acquisition and the exact folder layout are in **[data/README.md](data/README.md)**.
Short version: extract the zip so that `data/raw/train.csv` and `data/raw/train/<id>_<channel>.png` exist,
or use `python scripts/download_data.py --subset 400 | --full` with a Kaggle API token
in `~/.kaggle/kaggle.json` (never committed).

**Measured dataset statistics** (class counts, labels per image, co-occurrence, native
sizes, channel mean/std, near-duplicate pairs, per-split class counts) are written to
`reports/metrics/dataset_stats_<mode>.json` by `prepare_data.py` and visualised in
[notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). They are not reproduced here until the data is processed.

## 3. Biological context

The Human Protein Atlas images each protein in cultured human cell lines by
immunofluorescence. Every image has four stains:

| Channel | Stain | Why it is there |
|---|---|---|
| **green** | antibody against the **protein of interest** | the signal being classified |
| **blue** | DAPI, the **nucleus** | landmark: inside vs outside the nucleus |
| **red** | **microtubules** | landmark: cell extent, cytoskeleton |
| **yellow** | **endoplasmic reticulum** | landmark: ER network |

Localization is *relational*: "nucleoli" means green spots inside the blue nucleus;
"ER" means green overlapping yellow. Discarding the landmark channels, or fusing them
into RGB, throws away the reference frame the label is defined in. That is why the model
takes all four channels.

The 28 classes are very imbalanced. *Nucleoplasm* is in roughly 40% of images while
*Rods & rings*, *Lysosomes* and *Endosomes* have only tens of examples. Macro F1 is
therefore dominated by how well the rare classes are handled.

## 4. 4-channel pipeline

```
<id>_red.png ─┐
<id>_green.png├─► load (uint8, 16-bit/RGB exports reduced safely)
<id>_blue.png ├─► validate: all 4 present · decodable · same size · 32–4096 px · warn if constant
<id>_yellow.png┘
      ▼
stack (H, W, 4)  →  resize (antialiased, per channel)  →  [train only] augment
      ▼                                                    · 90° rotations + flips (8 dihedral)
normalize with per-channel mean/std                        · random resized crop 75–100%
measured on the TRAINING split only                        · per-channel gain/bias jitter
      ▼
tensor (4, S, S)  →  MobileNetV2 (4-ch)  →  28 logits  →  sigmoid  →  per-class thresholds
```

- `training/preprocess.py` is shared verbatim by training and the API, so the served
  preprocessing is the one that was evaluated.
- **Cache:** `prepare_data.py` decodes every PNG once into a resized `uint8` memmap.
  A 31k-image epoch then needs no PNG decoding.
- **RGB uploads** (website demo) are mapped R→red, G→green, B→blue,
  yellow ≈ min(R, G), and every response is flagged `input_mode: "demo_rgb"`.

## 5. Model

| | |
|---|---|
| Backbone | torchvision `mobilenet_v2`, ImageNet-1k weights |
| First conv | widened 3 → 4 inputs. RGB filters copied, **yellow filter = mean(red, green filters)** (yellow is red+green in colour space). `zeros` and `random` are configurable alternatives; `zeros` reproduces the pretrained RGB response exactly (unit-tested) |
| Head | Dropout(0.2) → Linear(1280, 28); bias initialised to 0 |
| Parameters | **2,260,028** |
| Output | 28 independent sigmoids |
| Grad-CAM layer | `features[-1]`, the last 1×1 conv block (1280 ch, stride 32) |

Why MobileNetV2: it fits the brief (CPU inference, modest GPU training). It is the light part of this project. The cost is in the data (31k four-channel
images), not the network. Larger backbones (EfficientNet, ResNet-50) are the natural next experiment, not
the baseline.

## 6. Training

`python -m training.train` (`MODE=smoke|dev|full`):

| Mode | Data | Size | Epochs | Purpose |
|---|---|---|---|---|
| `smoke` | 96 images (synthetic if `data/raw` is empty) | 64 px | 2 | proves the pipeline runs, on CPU or GPU, in seconds |
| `dev` | 25% random subset | 224 px | 10 | quick real-data iteration |
| `full` | all 31,072 | 224 px | 20 | final model (the brief's 224 px) |
| `hires` | all 31,072 | 384 px | 30 | optional experiment, ~3× the compute |

Overrides: `DATA_FRACTION`, `MAX_SAMPLES`, `IMAGE_SIZE`, `EPOCHS`, `BATCH_SIZE`, `NUM_WORKERS`, `LOSS`, `LR`.

- AdamW (lr 1e-3, wd 1e-4), OneCycle schedule with 10% warm-up, gradient clipping 1.0.
- **Mixed precision** (fp16 autocast + GradScaler) on CUDA; CPU works for smoke runs.
- **Gradient accumulation** (`train.grad_accum_steps`) for small GPUs.
- **Early stopping** (patience 5) on validation macro F1 at the best global threshold.
- Checkpoints: `checkpoints/<run>/last.pt` and `best.pt`. The evaluated best model is
  exported with its thresholds and normalization stats to `backend/models/hpa_mobilenetv2.pt`.
- **Class imbalance:** BCE is the baseline. `LOSS=weighted_bce` uses capped
  √(neg/pos) positive weights and `LOSS=focal` uses γ = 2. Per-class thresholds already
  absorb much of the imbalance, so the weighted losses are opt-in experiments to keep
  only if they beat BCE on validation.

**Measured speed on this machine** (RTX 5060 Laptop 8 GB, torch 2.11 + CUDA 12.8):
a full-data epoch takes **~31 s at 224 px**, against ~3.5 min at 384 px. Measured
bottlenecks shaped the data path:

| Change | Effect |
|---|---|
| no `channels_last` | that format was **8× slower** for this model here (127 vs 986 img/s) |
| workers send **uint8** batches; /255, intensity jitter and normalization run on the GPU (`GPUPrep`) | 4× less inter-process traffic. Epoch time fell from 101 s to 31 s |
| persistent DataLoader workers | Windows otherwise re-spawns (re-imports torch in) 8 workers twice per epoch |
| `pin_memory=False` | the pinning thread hit an uncatchable CUDA abort under memory pressure |

## 7. Evaluation

**Splits.** `prepare_data.py` produces train / val / test = 70 / 15 / 15 with
**iterative multi-label stratification** (`iterstrat`), so rare classes appear in every
split where possible.

**Leakage control.** The HPA training set contains near-identical fields of view.
Each image gets 64-bit difference hashes of its green and blue channels. Pairs within
3 bits on **both** are merged with union-find into duplicate groups, and the split is
made at **group level**, so a duplicate can never sit in train and test at once
(asserted in code and tested). Pairs found are written to `data/splits/<mode>_duplicates.csv`.

**Thresholds** (validation only):

| Strategy | Rule |
|---|---|
| `fixed_0.5` | naive baseline |
| `global` | one threshold maximizing validation macro F1 (grid 0.05–0.95) |
| `per_class` | each class's F1-optimal threshold. Classes with < 3 validation positives fall back to the global value, and ties resolve toward it |

The strategy with the higher validation macro F1 is served. **All three are reported on
the test split**, which is scored once. Test-time augmentation (mean over the 8 dihedral
transforms) is applied at evaluation.

**Metrics** (`training/metrics.py`): macro F1 (all 28 classes, zero-support = 0, as on
Kaggle) and macro F1 over classes present, micro F1, samples F1, macro/micro precision and recall,
exact-match ratio, Hamming loss, per-class P/R/F1/TP/FP/FN/ROC-AUC/AP.

Outputs: `reports/metrics/eval_<run>.json`, `per_class_<run>.csv`, saved probabilities
(`predictions_<run>.npz`), and figures in `reports/figures/` (per-class F1, threshold
comparison, per-class outcome table, training curves).

## 8. Grad-CAM

`training/gradcam.py` hooks `features[-1]`, back-propagates **one class logit**,
weights each of the 1280 feature maps by its spatially averaged gradient, keeps the
positive part and upsamples to the input size (a 7×7 grid at 224 px). The same code
powers `python -m training.gradcam` (report figures in `reports/figures/gradcam/`) and
the `/explain` endpoint. Each figure shows:

1. the original 4-channel composite, 2. the four channels separately, 3. predicted labels
with confidence vs. ground truth, 4. the Grad-CAM heatmap, 5. the overlay.

**What it answers:** *which spatial regions most increased this class's score*.
**What it does not answer:** whether the protein is biologically there. Grad-CAM is
coarse, depends on the chosen layer, and attributes model evidence, not causality. The
website and API say so on every explanation.

**Second view: gradient × input.** Grad-CAM is coarse (7×7 at 224 px). Gradient × input
(|∂logit/∂x · x|, box-smoothed) gives a full-resolution map and, summed per channel, the
**share of evidence from each stain**. A model that classifies *Nucleoli* mostly from the
blue nucleus channel rather than the green protein channel is relying on context, and
this makes that visible. Both maps appear in the report figures, the `/explain`
response (`saliency_overlay`, `channel_attribution`) and the website.

CPU cost (2 threads, measured): prediction 9 ms / Grad-CAM 38 ms at 224 px, and 23 ms / 109 ms at 384 px.

## 9. Results

All numbers below are measured on the **held-out test split (4,636 images)**. That split
was not used for training, model selection or threshold tuning. Served model: run 4
(`full` profile: 224 px, focal loss, 20 epochs, best validation epoch 20, 8-way TTA).
Sources: `backend/models/eval.json`, `reports/metrics/`, `reports/figures/`, and
`runs/<timestamp>_*/` for every run.

### Dataset statistics (measured)

| | |
|---|---|
| Images | 31,072, all 512×512 px, 4 channels |
| Labels per image | 1: 15,126 · 2: 12,485 · 3: 3,160 · 4: 299 · 5: 2 (mean 1.63) |
| Most frequent | Nucleoplasm 12,885 (41.5%) · Cytosol 8,228 · Plasma membrane 3,777 |
| Rarest | Rods & rings 11 · Microtubule ends 21 · Lysosomes 28 · Endosomes 45 |
| Imbalance (max/min) | 1,171× |
| Near-duplicates | 423 pairs (green AND blue dHash ≤ 3 bits); 402 images merged into groups; all pairs had identical labels |
| Split (group-aware, stratified) | train 21,761 · val 4,675 · test 4,636 |
| Channel mean / std (train) | red 0.080/0.129 · green 0.053/0.097 · blue 0.055/0.150 · yellow 0.082/0.132 |

### Loss comparison (validation, 6 epochs each, same split)

| Loss | Val macro F1 |
|---|---|
| BCE | 0.480 |
| weighted BCE (√(neg/pos), capped 10) | 0.497 |
| **focal (γ=2)** | **0.504** |

Focal loss was selected in this run; an earlier comparison on the same split picked weighted BCE
(0.501 vs focal 0.497). All three losses sit within 0.024 of each other, so the choice is within
single-run noise; per-class thresholds do most of the imbalance work.

### Test metrics by threshold strategy (served model)

| Strategy (chosen on validation) | Macro F1 | Micro F1 | Samples F1 | Exact match |
|---|---|---|---|---|
| fixed 0.5 | 0.539 | 0.691 | 0.664 | 0.435 |
| global 0.38 | 0.565 | 0.701 | 0.706 | 0.388 |
| **per-class** | **0.571** | **0.719** | **0.719** | **0.436** |

Threshold-free: macro ROC AUC **0.949**, macro average precision 0.654. Validation macro F1
with the same per-class thresholds was 0.655. The 0.08 gap to test is the optimism of
scoring thresholds on the data they were tuned on, which is why test is what's reported.

### Run-to-run variation (full profile)

| Run | Change | Best val macro F1 | Test macro F1 | Test micro F1 |
|---|---|---|---|---|
| 1 | early stopping patience 5 (stopped at epoch 16) | 0.584 | 0.557 | 0.698 |
| 2 | stopping allowed only after 75% of epochs (still stopped at 16) | 0.574 | 0.565 | 0.707 |
| 3 | full 20-epoch OneCycle schedule, weighted BCE | 0.562 | 0.558 | 0.706 |
| 4 | retrain: loss comparison re-run, focal loss selected, full schedule (**served**) | 0.570 | 0.571 | 0.719 |

With weighted BCE, the full low-learning-rate tail did not help (best validation epoch 11 in runs 1–3).
With focal loss the best validation epoch was 20, and test macro F1 rose by about 0.01, which is close to
the run-to-run spread. The ~0.56–0.57 plateau comes mainly from the model and resolution.

### Per-class F1 (test, per-class thresholds)

| Class | n | F1 | | Class | n | F1 |
|---|---|---|---|---|---|---|
| Microtubules | 160 | 0.855 | | Endoplasmic reticulum | 150 | 0.601 |
| Nucleoplasm | 1935 | 0.834 | | Focal adhesion sites | 79 | 0.592 |
| Nuclear membrane | 188 | 0.775 | | Cell junctions | 120 | 0.563 |
| Golgi apparatus | 424 | 0.771 | | Centrosome | 220 | 0.560 |
| Mitochondria | 443 | 0.751 | | Lysosomes | 4 | 0.545 |
| Intermediate filaments | 164 | 0.716 | | Microtubule organizing center | 138 | 0.542 |
| Nucleoli | 541 | 0.704 | | Endosomes | 7 | 0.500 |
| Aggresome | 48 | 0.698 | | Cytoplasmic bodies | 49 | 0.468 |
| Cytosol | 1231 | 0.688 | | Mitotic spindle | 32 | 0.431 |
| Actin filaments | 103 | 0.683 | | Peroxisomes | 8 | 0.400 |
| Plasma membrane | 566 | 0.676 | | Lipid droplets | 26 | 0.378 |
| Nucleoli fibrillar center | 234 | 0.641 | | Cytokinetic bridge | 80 | 0.348 |
| Nuclear bodies | 375 | 0.639 | | Microtubule ends | 3 | 0.000 |
| Nuclear speckles | 280 | 0.632 | | Rods & rings | 2 | 0.000 |

**Why macro F1 stops near 0.57:** the model *ranks* rare classes well (ROC AUC: Lysosomes
0.999, Endosomes 0.993, Peroxisomes 0.995), but those classes have only 2–8 test positives.
One or two misses swing their F1 by 0.2–0.5, and each class weighs 1/28 of macro F1. The
mitosis-related classes (Mitotic spindle, Cytokinetic bridge) are hard for a different
reason: they depend on fine structure that is lost at 224 px.

### Explainability

Grad-CAM and gradient × input figures for 8 test images are in `reports/figures/gradcam/`.
Averaged over those examples, gradient × input attributes **46% of the evidence to the green
protein channel**, 24% to yellow (ER), 20% to red (microtubules) and 12% to blue (nucleus).
The model mostly reads the protein channel and uses the landmarks as context.

### What would plausibly raise macro F1 (not done here)
- Higher resolution (`MODE=hires`, 384 px) for small and mitotic structures.
- 5-fold cross-validated thresholds instead of one validation split.
- The extra public HPA images used by top competition entries (rare classes need more examples).
- A larger backbone (EfficientNet/ResNet) or an ensemble, at the cost of CPU inference speed.

## 10. Architecture

```mermaid
flowchart LR
    subgraph Browser
        U[User uploads 4 channel PNGs<br/>or RGB demo image]
    end
    subgraph Vercel
        FE[Next.js + TypeScript + Tailwind<br/>static pages: Home · Predict · Explain · Model · Performance]
    end
    subgraph "Inference host (HF Spaces / Render, Docker, CPU)"
        API[FastAPI<br/>/predict · /explain · /health · /model-info]
        PRE[training.preprocess<br/>validate · resize · normalize]
        M[PyTorch MobileNetV2 4-ch<br/>eval · inference_mode · batch 1]
        CAM[Grad-CAM<br/>features-1 hooks]
    end
    U --> FE
    FE -- "multipart POST (CORS)" --> API
    API --> PRE --> M
    M --> CAM
    M -- "28 sigmoid probs + thresholds" --> API
    CAM -- "heatmap + overlay PNG (base64)" --> API
    API -- JSON --> FE
```

```mermaid
flowchart TD
    K[Kaggle zip → data/raw] --> P[prepare_data.py<br/>validate · cache memmap · dHash dedup<br/>group-aware multilabel split · channel stats]
    P --> T[train.py<br/>AMP · OneCycle · early stopping · checkpoints]
    T --> E[evaluate.py<br/>TTA · thresholds on val · metrics on test · figures]
    E --> X[backend/models/hpa_mobilenetv2.pt<br/>weights + thresholds + mean/std]
    E --> G[gradcam.py → reports/figures/gradcam]
    X --> S[sync_frontend.py / export_samples.py → frontend]
    X --> D[Docker image → inference host]
```

The PyTorch model never runs inside Vercel serverless functions. The browser calls the
backend directly, which avoids the serverless body-size limit and a second network hop.

## 11. API

Base URL: `http://localhost:8000` locally. Interactive docs at `/docs`.

| Method | Path | Input | Output |
|---|---|---|---|
| GET | `/health` | none | `status`, `model_loaded`, `model_trained`, `device`, `version` |
| GET | `/model-info` | none | architecture, classes, channels, image size, thresholds, training config, test metrics |
| POST | `/predict` | multipart `red`,`green`,`blue`,`yellow` **or** `image` (RGB → demo, RGBA/.npy → packed 4-ch); optional `top_k` | `predictions` (≥ threshold), `top_predictions`, `all_probabilities`, `model`, `num_classes`, `input_mode`, `warnings`, `inference_ms`, `disclaimer` |
| POST | `/explain` | same as `/predict` + optional `class_index` (0–27, default = top class) | `prediction`, `selected_class`, `images.{original, channels.*, heatmap, overlay}` as PNG data URLs, `cam_resolution`, `interpretation_note` |

```bash
curl -X POST localhost:8000/predict \
  -F red=@data/raw/train/ID_red.png -F green=@data/raw/train/ID_green.png \
  -F blue=@data/raw/train/ID_blue.png -F yellow=@data/raw/train/ID_yellow.png
```

```json
{
  "predictions": [{"label": "Mitochondria", "class_id": 23, "probability": 0.82, "threshold": 0.31, "predicted": true}],
  "top_predictions": ["..."],
  "model": "MobileNetV2",
  "num_classes": 28,
  "input_mode": "hpa_4channel",
  "warnings": []
}
```
(The values shown illustrate the schema only; they are not a measured prediction.)

Errors: `422` for missing/mismatched/corrupt channels or bad `class_index`, `413` for files
over `MAX_UPLOAD_MB` (10), and `503` if no model file is present (unless `ALLOW_UNTRAINED=1`).

Environment: `MODEL_PATH`, `ALLOWED_ORIGINS` (comma list), `ALLOWED_ORIGIN_REGEX`
(default `https://.*\.vercel\.app`), `TORCH_THREADS`, `INFERENCE_SIZE`, `MAX_UPLOAD_MB`.

## 12. Deployment

### Backend (choose one)

The image is CPU-only PyTorch, roughly 1 GB, and needs about 1 GB of RAM. Docker is
not installed on the build machine, so the image was not built there. The app itself
was run and tested with uvicorn.

**Hugging Face Spaces (recommended: free CPU tier, Docker SDK)**
```bash
python scripts/prepare_hf_space.py        # assembles hf_space/ (port 7860, Space README)
cd hf_space
git init && git lfs install && git lfs track "*.pt"
git remote add origin https://huggingface.co/spaces/<user>/hpa-api
git add . && git commit -m "deploy" && git push -u origin main
```
In the Space settings add the variable `ALLOWED_ORIGINS=https://<your-app>.vercel.app`.
The API is then at `https://<user>-hpa-api.hf.space`. Free Spaces sleep when idle, and
the first request after that takes about 30 s.

**Render / Railway (Dockerfile)**
- New Web Service → this repo → Docker, with **Dockerfile path `backend/Dockerfile`** and
  **build context = repository root**. The image copies the shared `training/` modules.
- Env vars: `ALLOWED_ORIGINS`, optionally `TORCH_THREADS`. Render injects `PORT`, which the image respects.

**Local Docker**
```bash
docker build -f backend/Dockerfile -t hpa-api .
docker run -p 8000:8000 -e ALLOWED_ORIGINS=http://localhost:3000 hpa-api
```

### Frontend → Vercel
1. Import the repo in Vercel and set **Root Directory = `frontend`**.
2. Env var `NEXT_PUBLIC_API_URL=https://<backend-host>` (no trailing slash).
3. Deploy. Details in [frontend/README.md](frontend/README.md).

Optional: `python -m training.export_onnx` writes an ONNX model and checks parity
(max logit difference 3e-6 measured). ONNX Runtime is faster on CPU, but Grad-CAM needs
gradients, so the API stays on PyTorch.

## 13. Quick start / reproducibility

```powershell
# 1. environment (Windows shown; use bin/ instead of Scripts/ on Linux/macOS)
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt

# 2. verify everything without any data (synthetic 4-channel images)
.venv\Scripts\python -m pytest                    # 40 tests
$env:MODE="smoke"; .venv\Scripts\python -m training.train

# 3. real data: extract the Kaggle zip into data\raw (see data/README.md), then
.venv\Scripts\python scripts\run_all.py --mode dev    # quick real run
.venv\Scripts\python scripts\run_all.py --mode full   # final model, figures, samples, notebooks

# 4. run the app locally
cd backend;  ..\.venv\Scripts\python -m uvicorn app.main:app --port 8000
cd frontend; npm install; npm run dev                 # http://localhost:3000
```

Reproducibility: fixed seed (42) for subsampling, splits, initialisation and
augmentation streams. Splits are saved to `data/splits/` and channel statistics to
`<mode>_meta.json`. The exported checkpoint carries its own config, thresholds and
normalization. Exact package versions: torch 2.11.0, torchvision 0.26.0, numpy 2.5,
scikit-learn 1.9, FastAPI 0.142, Next.js 16.3. cuDNN autotuning (`benchmark=True`) makes
GPU runs fast but not bit-identical.

## 14. Project structure

```
human-protein-atlas-xai/
├── .github/workflows/ci.yml     # pytest + frontend lint/build on every push
├── configs/config.yaml          # all hyper-parameters + smoke/dev/full profiles
├── training/
│   ├── constants.py             # 28 class names, channels, disclaimer
│   ├── preprocess.py            # 4-channel I/O, validation, resize, normalize (shared with API)
│   ├── dataset.py               # label parsing, synthetic data, memmap cache, augmentation, Dataset
│   ├── prepare_data.py          # cache + dHash dedup + group-aware multilabel split + stats
│   ├── model.py                 # 4-channel MobileNetV2, checkpoint I/O
│   ├── losses.py                # BCE / weighted BCE / focal
│   ├── metrics.py               # multi-label metrics, global & per-class thresholds
│   ├── train.py                 # AMP, accumulation, OneCycle, early stopping
│   ├── evaluate.py              # TTA, threshold selection, test metrics, figures, export
│   ├── gradcam.py               # Grad-CAM + example figures
│   └── export_onnx.py           # optional ONNX export + parity check
├── backend/
│   ├── app/{main,schemas,inference,explainability}.py
│   ├── models/                  # exported hpa_mobilenetv2.pt + model_meta.json + eval.json
│   ├── requirements.txt         # CPU torch
│   └── Dockerfile               # build from repo root
├── frontend/                    # Next.js 16 + TS + Tailwind 4 (see frontend/README.md)
├── notebooks/                   # 01_eda.ipynb, 02_results.ipynb (+ build_notebooks.py)
├── scripts/                     # download_data, run_all, export_samples, sync_frontend, prepare_hf_space
├── reports/{figures,metrics,logs}/
├── tests/                       # 40 tests: loading, labels, model, metrics/split, API, Grad-CAM
├── data/README.md               # where to put the Kaggle data (not committed)
└── LICENSE
```

## 15. Limitations

- **Macro F1 plateaus near 0.56–0.57** across four full runs (§9); rare classes dominate the gap.
- **Rare classes:** several classes have only tens of images, and a 15% test split gives a
  handful of positives each, so their F1 values (and therefore macro F1) are noisy.
  Reporting `macro_f1_present` and per-class support makes this visible.
- **Threshold selection on a single validation split** can overfit for rare classes. The
  fallback rule limits this; cross-validated thresholds would be better.
- **Image-level labels:** HPA labels describe the whole field of view, while individual
  cells can differ (the 2021 HPA single-cell competition addresses this).
- **Resolution:** 224 px is a 2.3× downsample of 512 px. Small structures (Rods & rings, microtubule
  ends) may need full resolution or larger crops; the `hires` (384 px) profile is the first thing to try.
- **Grad-CAM** is low-resolution (7×7 at 224 px) and layer-dependent. It shows model
  evidence, not biological truth.
- **Domain shift:** other microscopes, stains or cell lines, and RGB uploads (demo mode),
  are outside the training distribution.
- **Duplicate detection** uses perceptual hashes at one threshold. Crops or rotated
  duplicates may slip through.

> **Disclaimer.** This model is a research/educational prototype for protein
> localization classification. Predictions should not be interpreted as definitive
> biological conclusions.
