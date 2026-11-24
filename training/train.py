"""Train MobileNetV2 (4-channel) for 28-class multi-label HPA classification.

    MODE=smoke python -m training.train      # seconds on CPU, synthetic data if needed
    MODE=dev   python -m training.train      # 25% of data at 224 px
    MODE=full  python -m training.train      # all data at 384 px

Data preparation (cache, dedup, split) runs automatically if missing. After training,
the best checkpoint is evaluated on the held-out test split (see evaluate.py).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from . import prepare_data
from .config import load_config
from .dataset import HPADataset, ImageCache, parse_labels, to_multi_hot
from .losses import build_loss
from .metrics import best_global_threshold, multilabel_metrics, threshold_grid
from .model import build_model, default_meta, save_checkpoint


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Note: channels_last was measured 8x SLOWER for this model on an RTX 5060 (torch 2.11), so NCHW is used.
    torch.backends.cudnn.benchmark = True


def load_prepared(cfg: dict, force: bool = False) -> tuple[pd.DataFrame, dict]:
    """Return (splits dataframe, meta), running prepare_data if needed."""
    sd = Path(cfg["paths"]["splits_dir"])
    mode, size = cfg["mode"], int(cfg["run"]["image_size"])
    splits_p, meta_p = sd / f"{mode}_splits.csv", sd / f"{mode}_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else None
    if force or meta is None or meta["image_size"] != size or not Path(meta["cache_path"]).is_file():
        prepare_data.main(["--mode", mode])
        meta = json.loads(meta_p.read_text())
    df = pd.read_csv(splits_p, dtype={"Id": str, "Target": str})
    return df, meta


def make_datasets(cfg: dict, df: pd.DataFrame, meta: dict, train_augment: bool = True) -> dict[str, HPADataset]:
    size = int(cfg["run"]["image_size"])
    use_cache = cfg["data"]["use_cache"]
    cache = ImageCache(meta["cache_path"], meta["n_samples"], meta["image_size"]) if use_cache else None
    image_dir = None
    if not use_cache:
        _, image_dir, _ = prepare_data.resolve_data_paths(cfg)
    out = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        y = np.stack([to_multi_hot(parse_labels(t)) for t in part["Target"]]) if len(part) else np.zeros((0, 28), np.float32)
        out[split] = HPADataset(
            part["Id"].tolist(), y, size, image_dir=image_dir, cache=cache,
            cache_rows=part["cache_row"].to_numpy() if cache is not None else None,
            mean=meta["mean"], std=meta["std"],
            augment_cfg=cfg["augment"] if (split == "train" and train_augment) else None,
            seed=cfg["seed"], as_uint8=True,
        )
    return out


def make_loader(ds: HPADataset, batch_size: int, shuffle: bool, num_workers: int, device: str) -> DataLoader:
    # pin_memory is off: on Windows the pinning thread's page-locked allocations aborted the
    # process (uncatchable C++ CUDA error) when RAM was tight; the speed cost is small here.
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=False, drop_last=shuffle and len(ds) > batch_size,
                      # persistent: Windows spawns workers by re-importing torch, ~10 s per epoch otherwise
                      persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None)


class GPUPrep:
    """uint8 batch [B, 4, S, S] -> normalized float on the device, with optional intensity jitter.

    Float tensors pass through unchanged, so loaders built without as_uint8 still work.
    """

    def __init__(self, mean, std, device: str, jitter: float = 0.0):
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, -1, 1, 1)
        self.device, self.jitter = device, float(jitter)

    def __call__(self, x: torch.Tensor, train: bool = False) -> torch.Tensor:
        x = x.to(self.device, non_blocking=True)
        if x.dtype != torch.uint8:
            return x
        x = x.float().div_(255.0)
        if train and self.jitter > 0:
            b, c = x.shape[:2]
            j = self.jitter
            gain = torch.empty(b, c, 1, 1, device=self.device).uniform_(1 - j, 1 + j)
            bias = torch.empty(b, c, 1, 1, device=self.device).uniform_(-j / 10, j / 10)
            x = (x * gain + bias).clamp_(0.0, 1.0)
        return (x - self.mean) / self.std


D4 = [(k, f) for k in range(4) for f in (False, True)]


@torch.no_grad()
def predict_probs(model, loader, device: str, tta: bool = False, amp: bool = True,
                  prep: GPUPrep | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Sigmoid probabilities [N, 28] (and targets) in dataset order. TTA = mean over the 8 D4 transforms."""
    model.eval()
    probs, ys = [], []
    transforms = D4 if tta else [(0, False)]
    ds = loader.dataset
    prep = prep or GPUPrep(ds.mean, ds.std, device)
    for x, y, _ in loader:
        x = prep(x)
        acc = torch.zeros((x.shape[0], y.shape[1]), device=device)
        for k, flip in transforms:
            xt = torch.rot90(x, k, dims=(2, 3))
            xt = torch.flip(xt, dims=(3,)) if flip else xt
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
                acc += torch.sigmoid(model(xt).float())
        probs.append((acc / len(transforms)).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def keep_awake(on: bool = True) -> None:
    """Stop Windows from sleeping while training (a sleep kills the CUDA context).

    Uses SetThreadExecutionState, which lasts only while this process runs; no system
    settings change. Closing a laptop lid can still suspend the machine. No-op elsewhere.
    """
    if sys.platform != "win32":
        return
    import ctypes

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def train(cfg: dict, run_name: str | None = None, run_eval: bool = True, resume: bool = False) -> dict:
    keep_awake(True)
    try:
        return _train(cfg, run_name, run_eval, resume)
    finally:
        keep_awake(False)


def _train(cfg: dict, run_name: str | None, run_eval: bool, resume: bool) -> dict:
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = cfg["run"]
    tcfg = cfg["train"]
    amp = bool(tcfg["amp"]) and device == "cuda"
    run_name = run_name or f"{cfg['mode']}_{tcfg['loss']}_{run['image_size']}"
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"]) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    df, meta = load_prepared(cfg)
    ds = make_datasets(cfg, df, meta)
    nw = int(cfg["data"]["num_workers"])
    bs = int(run["batch_size"])
    train_loader = make_loader(ds["train"], bs, True, nw, device)
    val_loader = make_loader(ds["val"], bs * 2, False, nw, device)
    print(f"[train] run={run_name} device={device} amp={amp} sizes: "
          f"train={len(ds['train'])} val={len(ds['val'])} test={len(ds['test'])} img={run['image_size']}")

    model = build_model(pretrained=cfg["model"]["pretrained"], dropout=cfg["model"]["dropout"],
                        yellow_init=cfg["model"]["yellow_init"]).to(device)
    criterion = build_loss(tcfg["loss"], ds["train"].labels, tcfg["focal_gamma"], tcfg["pos_weight_cap"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])

    epochs = int(run["epochs"])
    accum = max(1, int(tcfg["grad_accum_steps"]))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum))
    if tcfg["scheduler"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=tcfg["lr"], epochs=epochs,
                                                    steps_per_epoch=steps_per_epoch, pct_start=tcfg["warmup_pct"])
    elif tcfg["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    per_step = tcfg["scheduler"] in ("onecycle", "cosine")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    prep = GPUPrep(meta["mean"], meta["std"], device, cfg["augment"].get("intensity_jitter", 0.0))
    grid = threshold_grid(cfg["eval"]["threshold_grid"])

    history, best, bad_epochs, start_epoch = [], -1.0, 0, 1
    state_path = ckpt_dir / "train_state.pt"
    if resume and state_path.is_file():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        scaler.load_state_dict(st["scaler"])
        history, best, bad_epochs, start_epoch = st["history"], st["best"], st["bad_epochs"], st["epoch"] + 1
        print(f"[train] resumed {run_name} after epoch {st['epoch']} (best val macro F1 {best:.4f})")
    elif resume:
        print(f"[train] --resume: no {state_path.name} found, starting from scratch")
    model_meta = default_meta(run["image_size"], meta["mean"], meta["std"], dropout=cfg["model"]["dropout"],
                              mode=cfg["mode"], run_name=run_name, synthetic=meta["synthetic"],
                              loss=tcfg["loss"], train_config={"run": run, "train": tcfg, "augment": cfg["augment"],
                                                               "model": cfg["model"]})
    for epoch in range(start_epoch, epochs + 1):
        ds["train"].epoch = epoch
        model.train()
        t0, running, n_seen = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y, _) in enumerate(train_loader, 1):
            x = prep(x, train=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = criterion(model(x).float(), y)
            scaler.scale(loss / accum).backward()
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if per_step:
                    sched.step()
            running += loss.item() * len(x)
            n_seen += len(x)
        train_loss = running / max(n_seen, 1)

        probs, yv = predict_probs(model, val_loader, device, tta=False, amp=amp, prep=prep)
        val_loss = float(torch.nn.functional.binary_cross_entropy(
            torch.from_numpy(probs).clamp(1e-6, 1 - 1e-6), torch.from_numpy(yv)).item())
        m05 = multilabel_metrics(yv, probs >= 0.5)
        t_opt, f1_opt = best_global_threshold(yv, probs, grid)
        if not per_step:
            sched.step(f1_opt)
        rec = {"epoch": epoch, "train_loss": train_loss, "val_bce": val_loss, "val_macro_f1@0.5": m05["macro_f1"],
               "val_micro_f1@0.5": m05["micro_f1"], "val_macro_f1@best_global": f1_opt, "best_global_t": t_opt,
               "lr": optimizer.param_groups[0]["lr"], "epoch_seconds": round(time.time() - t0, 1)}
        history.append(rec)
        improved = f1_opt > best + 1e-4
        print(f"[train] ep {epoch:02d}/{epochs} loss {train_loss:.4f} val_bce {val_loss:.4f} "
              f"macroF1@0.5 {m05['macro_f1']:.4f} macroF1@{t_opt:.2f} {f1_opt:.4f} "
              f"microF1@0.5 {m05['micro_f1']:.4f} ({rec['epoch_seconds']}s){' *' if improved else ''}", flush=True)

        save_checkpoint(ckpt_dir / "last.pt", model, {**model_meta, "epoch": epoch})
        if improved:
            best, bad_epochs = f1_opt, 0
            save_checkpoint(ckpt_dir / "best.pt", model, {**model_meta, "epoch": epoch, "val_macro_f1_selection": f1_opt})
        else:
            bad_epochs += 1
        # full training state, so a crash/sleep can be continued with --resume
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "history": history, "best": best,
                    "bad_epochs": bad_epochs}, state_path)
        (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))
        min_epoch = int(epochs * float(tcfg.get("early_stopping_start", 0.0)))
        if bad_epochs >= int(tcfg["early_stopping_patience"]) and epoch >= min_epoch:
            print(f"[train] early stopping after {epoch} epochs (no val improvement for {bad_epochs})")
            break

    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2))
    rep = Path(cfg["paths"]["reports_dir"]) / "metrics"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"history_{run_name}.json").write_text(json.dumps(history, indent=2))
    print(f"[train] best val macro F1 (global-threshold, selection metric): {best:.4f}")

    result = {"run_name": run_name, "checkpoint": str(ckpt_dir / "best.pt"), "best_val_macro_f1": best, "history": history}
    if run_eval:
        from .evaluate import evaluate
        result["eval"] = evaluate(cfg, ckpt_dir / "best.pt", run_name=run_name)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default=None, help="smoke | dev | full (default: MODE env or config)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--loss", default=None, help="bce | weighted_bce | focal")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/train_state.pt")
    args = ap.parse_args(argv)
    overrides = {"train.loss": args.loss} if args.loss else {}
    cfg = load_config(mode=args.mode, overrides=overrides)
    train(cfg, args.run_name, run_eval=not args.no_eval, resume=args.resume)


if __name__ == "__main__":
    main()
