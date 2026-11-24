# Data

Nothing in `data/` is committed except this file and `raw/.gitkeep`.

## Where to put the Kaggle download

Extract the competition zip **into `data/raw/`** so you end up with exactly:

```
human_protein_atlas/
└── data/
    └── raw/
        ├── train.csv                    # Id,Target   (31,072 rows)
        ├── sample_submission.csv        # not used (Kaggle test labels are hidden)
        ├── train/
        │   ├── 00070df0-bbc3-11e8-b2bc-ac1f6b6435d0_red.png
        │   ├── 00070df0-bbc3-11e8-b2bc-ac1f6b6435d0_green.png
        │   ├── 00070df0-bbc3-11e8-b2bc-ac1f6b6435d0_blue.png
        │   ├── 00070df0-bbc3-11e8-b2bc-ac1f6b6435d0_yellow.png
        │   └── ...                      # 4 PNGs per Id
        └── test/                        # optional, unused for training
```

Windows (PowerShell), from the project root:

```powershell
Expand-Archive -Path "$HOME\Downloads\human-protein-atlas-image-classification.zip" -DestinationPath data\raw
```

or with 7-Zip (much faster for ~124k small files):

```powershell
& "C:\Program Files\7-Zip\7z.exe" x "$HOME\Downloads\human-protein-atlas-image-classification.zip" -odata\raw
```

If the archive contains nested `train.zip` / `test.zip`, extract `train.zip` into
`data/raw/train/` as well. The PNGs must sit directly in `data/raw/train/`, not in
`data/raw/train/train/`.

Check the layout:

```powershell
.venv\Scripts\python -c "from training.dataset import available_ids; print(len(available_ids('data/raw/train')))"
# expect 31072
```

## Or download with the Kaggle API

1. kaggle.com → *Settings* → *API* → **Create New Token**, which downloads `kaggle.json`.
2. Save it as `C:\Users\<you>\.kaggle\kaggle.json` (Linux/macOS: `~/.kaggle/kaggle.json`, `chmod 600`).
   Alternatively set the `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.
   **Never commit this file.** `.gitignore` blocks `kaggle.json` and `.env*`.
3. Accept the competition rules once:
   https://www.kaggle.com/competitions/human-protein-atlas-image-classification/rules
4. Then either:

```bash
python scripts/download_data.py --subset 400   # train.csv + 400 random samples (fast, for dev checks)
python scripts/download_data.py --full         # everything (~19 GB), extracted into data/raw/
```

Partial downloads work: `prepare_data.py` uses only the ids whose four channel files exist.

## Generated folders

| Folder | Created by | Content |
|---|---|---|
| `synthetic/` | smoke mode when `raw/` is empty | tiny fake 4-channel dataset (for pipeline tests only) |
| `cache/` | `training/prepare_data.py` | resized uint8 memmap per mode/size (full @384 px is about 18 GB) |
| `splits/` | `training/prepare_data.py` | `<mode>_splits.csv` (train/val/test + duplicate group), `<mode>_meta.json` (channel stats, counts), `<mode>_duplicates.csv` |
