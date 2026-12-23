#!/usr/bin/env python3
"""Experiment 2: self-supervised signal reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    CNNAutoencoder,
    DenseAutoencoder,
    append_epoch,
    list_all_split_files,
    list_unlabeled,
    load_signal_stack,
    loader,
    normalize_by_train,
    regression_metrics,
    save_json,
    set_seed,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
CHANNEL_SET = TOP4_CHANNELS
FOLDS = [1, 2, 3, 4]
ARCHITECTURES = ["dense_autoencoder", "cnn_autoencoder", "masked_cnn_autoencoder"]
DATA_MODES = ["unlabeled_only", "all_128"]
MASK_FRAC = 0.25
# =========================


def maybe_mask(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    if not enabled:
        return x
    masked = x.clone()
    time_len = masked.shape[-1]
    mask_len = max(1, int(time_len * MASK_FRAC))
    start = torch.randint(0, time_len - mask_len + 1, (1,), device=masked.device).item()
    masked[:, :, start:start + mask_len] = 0.0
    return masked


def train_one(model: nn.Module, train_loader, val_loader, out_dir: Path, masked: bool) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb in train_loader:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            pred = model(maybe_mask(xb, masked))
            loss = loss_fn(pred, xb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb in val_loader:
                xb = xb.to(DEVICE)
                val_losses.append(float(loss_fn(model(maybe_mask(xb, masked)), xb).item()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        append_epoch(out_dir / "epoch_log.csv", {"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out_dir / "model.pt")
    return best_val


def evaluate(model: nn.Module, x: np.ndarray, masked: bool) -> dict[str, float]:
    preds = []
    ys = []
    model.eval()
    with torch.no_grad():
        for xb in loader(x, None, BATCH_SIZE, False):
            xb = xb.to(DEVICE)
            pred = model(maybe_mask(xb, masked))
            preds.append(pred.cpu().numpy())
            ys.append(xb.cpu().numpy())
    return regression_metrics(np.concatenate(ys), np.concatenate(preds))


def main() -> None:
    rows = []
    for data_mode in DATA_MODES:
        for arch in ARCHITECTURES:
            for fold in FOLDS:
                if data_mode == "unlabeled_only":
                    paths = list_unlabeled(fold)
                    note = "strict: only fold train_unlabeled files are used"
                else:
                    paths = list_all_split_files(fold, include_test=True)
                    note = "non-strict: uses all files in this fold including labeled test files without labels"

                x = load_signal_stack(paths, CHANNEL_SET)
                rng = np.random.default_rng(42)
                order = rng.permutation(len(x))
                split_at = max(1, int(len(x) * 0.8))
                train_idx, val_idx = order[:split_at], order[split_at:]
                x_train_raw, x_val_raw = x[train_idx], x[val_idx]
                x_train, x_val, scaler = normalize_by_train(x_train_raw, x_val_raw)

                for run_name, seed in SEED_RUNS:
                    set_seed(seed)
                    out_dir = OUT_ROOT / "02_self_supervised" / data_mode / arch / f"fold_{fold:02d}" / run_name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    masked = arch.startswith("masked")
                    if arch == "dense_autoencoder":
                        make_model = lambda: DenseAutoencoder(int(np.prod(x_train.shape[1:]))).to(DEVICE)
                    elif arch in {"cnn_autoencoder", "masked_cnn_autoencoder"}:
                        make_model = lambda: CNNAutoencoder(x_train.shape[1]).to(DEVICE)
                    else:
                        raise ValueError(arch)

                    save_json(out_dir / "config.json", {
                        "experiment": "self_supervised",
                        "data_mode": data_mode,
                        "architecture": arch,
                        "fold": fold,
                        "seed": seed,
                        "epochs": EPOCHS,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "channels": CHANNEL_SET,
                        "normalization": scaler,
                        "note": note,
                        "files": [p.name for p in paths],
                    })
                    model = make_model()
                    best_val = train_one(model, loader(x_train, None, BATCH_SIZE), loader(x_val, None, BATCH_SIZE, False), out_dir, masked)
                    model = make_model()
                    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
                    metrics = {"best_val_mse": best_val, "val_metrics": evaluate(model, x_val, masked)}
                    save_json(out_dir / "metrics.json", metrics)
                    rows.append({"data_mode": data_mode, "arch": arch, "fold": fold, "run": run_name, "seed": seed, **metrics["val_metrics"]})
    save_json(OUT_ROOT / "02_self_supervised" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
