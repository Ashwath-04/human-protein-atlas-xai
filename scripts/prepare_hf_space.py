"""Assemble a self-contained Hugging Face Space (Docker SDK) folder in hf_space/.

    python scripts/prepare_hf_space.py
    cd hf_space && git init && git remote add origin https://huggingface.co/spaces/<user>/<space> \
        && git add . && git commit -m "deploy" && git push -u origin main --force

Spaces serve on port 7860; ALLOWED_ORIGINS should be set as a Space variable to your
Vercel URL.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hf_space"

README = """---
title: HPA Protein Localization API
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

FastAPI inference service for a 4-channel MobileNetV2 trained on the Human Protein Atlas
Image Classification data (28-class multi-label) with Grad-CAM explanations.
Endpoints: `GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`, docs at `/docs`.

Research/educational prototype; predictions are not definitive biological conclusions.
"""


def main():
    if not (ROOT / "backend" / "models" / "hpa_mobilenetv2.pt").is_file():
        raise SystemExit("backend/models/hpa_mobilenetv2.pt missing: train and evaluate a model first.")
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "training").mkdir(parents=True)
    for f in ("__init__.py", "constants.py", "preprocess.py", "model.py", "gradcam.py"):
        shutil.copy(ROOT / "training" / f, OUT / "training" / f)
    shutil.copytree(ROOT / "backend" / "app", OUT / "app", ignore=shutil.ignore_patterns("__pycache__"))
    (OUT / "models").mkdir()
    for f in ("hpa_mobilenetv2.pt", "model_meta.json", "eval.json"):
        if (ROOT / "backend" / "models" / f).is_file():
            shutil.copy(ROOT / "backend" / "models" / f, OUT / "models" / f)
    shutil.copy(ROOT / "backend" / "requirements.txt", OUT / "requirements.txt")
    dockerfile = (ROOT / "backend" / "Dockerfile").read_text()
    dockerfile = (dockerfile.replace("COPY backend/requirements.txt .", "COPY requirements.txt .")
                  .replace("COPY training/__init__.py training/constants.py training/preprocess.py "
                           "training/model.py training/gradcam.py training/", "COPY training training")
                  .replace("COPY backend/app app", "COPY app app")
                  .replace("COPY backend/models models", "COPY models models")
                  .replace("PORT=8000", "PORT=7860").replace("EXPOSE 8000", "EXPOSE 7860"))
    (OUT / "Dockerfile").write_text(dockerfile)
    (OUT / "README.md").write_text(README)
    print(f"Space folder ready: {OUT}")


if __name__ == "__main__":
    main()
