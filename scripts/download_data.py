"""Download the HPA Image Classification competition data with the Kaggle API.

Prerequisites (never commit the token):
  1. kaggle.com -> Settings -> API -> "Create New Token" -> kaggle.json
  2. Put it at  ~/.kaggle/kaggle.json   (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)
     or set KAGGLE_USERNAME / KAGGLE_KEY environment variables.
  3. Accept the rules once at
     https://www.kaggle.com/competitions/human-protein-atlas-image-classification/rules

Usage
  python scripts/download_data.py --subset 400   # train.csv + 400 random ids (1,600 PNGs, ~0.25 GB)
  python scripts/download_data.py --full         # whole competition zip (~19 GB), extracted to data/raw/
"""

from __future__ import annotations

import argparse
import random
import sys
import zipfile
from pathlib import Path

COMPETITION = "human-protein-atlas-image-classification"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CHANNELS = ["red", "green", "blue", "yellow"]


def api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("pip install kaggle")
    a = KaggleApi()
    try:
        a.authenticate()
    except Exception as exc:  # missing/invalid credentials
        sys.exit(f"Kaggle authentication failed: {exc}\nSee the instructions at the top of this file.")
    return a


def unzip_all(folder: Path):
    for z in folder.rglob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(z.parent)
        z.unlink()


def download_full(a):
    RAW.mkdir(parents=True, exist_ok=True)
    print(f"Downloading full competition data to {RAW} (~19 GB, this takes a while)...")
    a.competition_download_files(COMPETITION, path=str(RAW), quiet=False)
    print("Extracting...")
    unzip_all(RAW)
    print("Done. Expect data/raw/train.csv and data/raw/train/<id>_<channel>.png")


def download_subset(a, n: int, seed: int):
    (RAW / "train").mkdir(parents=True, exist_ok=True)
    a.competition_download_file(COMPETITION, "train.csv", path=str(RAW), quiet=True)
    unzip_all(RAW)
    ids = [line.split(",")[0] for line in (RAW / "train.csv").read_text().splitlines()[1:]]
    random.Random(seed).shuffle(ids)
    todo = ids[:n]
    print(f"Downloading {len(todo)} samples x 4 channels into {RAW / 'train'} ...")
    for i, uid in enumerate(todo, 1):
        for c in CHANNELS:
            target = RAW / "train" / f"{uid}_{c}.png"
            if not target.exists():
                a.competition_download_file(COMPETITION, f"train/{uid}_{c}.png", path=str(RAW / "train"), quiet=True)
        if i % 25 == 0:
            unzip_all(RAW / "train")
            print(f"  {i}/{len(todo)}")
    unzip_all(RAW / "train")
    print("Done. prepare_data.py uses only ids whose 4 channels are present.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--full", action="store_true")
    g.add_argument("--subset", type=int, metavar="N")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    a = api()
    download_full(a) if args.full else download_subset(a, args.subset, args.seed)


if __name__ == "__main__":
    main()
