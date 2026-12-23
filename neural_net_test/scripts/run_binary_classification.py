#!/usr/bin/env python3
"""Experiment 1: neural-network binary classification."""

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

from neural_net_test.scripts.date_splits import rank_training_axes
from neural_net_test.scripts.common_nn import (
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    CNN1DClassifier,
    MLPClassifier,
    TinyInceptionClassifier,
    append_epoch,
    basic_features,
    binary_metrics,
    list_labeled,
    load_signal_stack,
    loader,
    normalize_train_val_test,
    save_json,
    set_seed,
    threshold_metrics,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
AXIS_COUNT = 4
FOLDS = [1, 2, 3, 4]
ARCHITECTURES = ["mlp_features", "cnn1d_raw", "tiny_inception_raw"]
# =========================


def train_one(model: nn.Module, train_loader, val_loader, out_dir: Path) -> tuple[float, float]:
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        val_probs = []
        val_targets = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                loss = loss_fn(logits, yb)
                val_losses.append(float(loss.item()))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_targets.extend(yb.cpu().numpy().tolist())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        val_f1 = float(binary_metrics(np.asarray(val_targets), np.asarray(val_probs))["f1"])
        append_epoch(out_dir / "epoch_log.csv", {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_f1_at_0_5": val_f1})

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "model.pt")

    return best_val, float(best_epoch)


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader(x, y, batch_size=BATCH_SIZE, shuffle=False):
            logits = model(xb.to(DEVICE))
            probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(probs)


def main() -> None:
    result_rows = []
    for arch in ARCHITECTURES:
        for fold in FOLDS:
            train_paths, y_train = list_labeled(fold, "train")
            val_paths, y_val = list_labeled(fold, "val")
            test_paths, y_test = list_labeled(fold, "test")

            ranking = rank_training_axes(train_paths, y_train)
            axes = [r["index"] for r in ranking[:AXIS_COUNT]]
            x_train_raw = load_signal_stack(train_paths, axes)
            x_val_raw = load_signal_stack(val_paths, axes)
            x_test_raw = load_signal_stack(test_paths, axes)
            x_train_raw, x_val_raw, x_test_raw, scaler = normalize_train_val_test(x_train_raw, x_val_raw, x_test_raw)

            if arch == "mlp_features":
                x_train = basic_features(x_train_raw)
                x_val = basic_features(x_val_raw)
                x_test = basic_features(x_test_raw)
                feat_mean = x_train.mean(axis=0, keepdims=True)
                feat_std = np.where(x_train.std(axis=0, keepdims=True) < 1e-6, 1e-6, x_train.std(axis=0, keepdims=True))
                x_train = ((x_train - feat_mean) / feat_std).astype(np.float32)
                x_val = ((x_val - feat_mean) / feat_std).astype(np.float32)
                x_test = ((x_test - feat_mean) / feat_std).astype(np.float32)
                make_model = lambda: MLPClassifier(x_train.shape[1]).to(DEVICE)
            elif arch == "cnn1d_raw":
                x_train, x_val, x_test = x_train_raw, x_val_raw, x_test_raw
                make_model = lambda: CNN1DClassifier(x_train.shape[1]).to(DEVICE)
            elif arch == "tiny_inception_raw":
                x_train, x_val, x_test = x_train_raw, x_val_raw, x_test_raw
                make_model = lambda: TinyInceptionClassifier(x_train.shape[1]).to(DEVICE)
            else:
                raise ValueError(arch)

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / "01_binary_classification" / arch / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                config = {
                    "experiment": "binary_classification",
                    "label_source": "readme",
                    "sensor_axes": [r["axis"] for r in ranking[:AXIS_COUNT]],
                    "architecture": arch,
                    "fold": fold,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "channels": axes,
                    "normalization": scaler,
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                }
                save_json(out_dir / "config.json", config)

                model = make_model()
                best_val, best_epoch = train_one(model, loader(x_train, y_train, BATCH_SIZE), loader(x_val, y_val, BATCH_SIZE, False), out_dir)
                model = make_model()
                model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))

                metrics = {
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, predict(model, x_val, y_val),
                                        y_test, predict(model, x_test, y_test)),
                }
                save_json(out_dir / "metrics.json", metrics)
                result_rows.append({
                    "arch": arch, "fold": fold, "run": run_name, "seed": seed,
                    **{f"test_{k}": v for k, v in metrics["test_fixed_0_5"].items()
                       if not isinstance(v, list)},
                    "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                })

    save_json(OUT_ROOT / "01_binary_classification" / "summary.json", result_rows)
    print(json.dumps(result_rows[-5:], indent=2))


if __name__ == "__main__":
    main()
