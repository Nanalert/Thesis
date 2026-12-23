#!/usr/bin/env python3
"""CNN-LSTM binary classification tests.

Neural-network only. Same split, seed-repeat rule, and output logging style.
"""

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
    resize_signal,
    threshold_metrics,
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    append_epoch,
    binary_metrics,
    list_labeled,
    load_csv12,
    load_signal_stack,
    loader,
    normalize_train_val_test,
    save_json,
    set_seed,
    tune_threshold,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
PATIENCE = 15
FOLDS = [1, 2, 3, 4]
TOP4 = TOP4_CHANNELS
ALL12 = list(range(12))
FIXED_LENGTH = 512

CONFIGS = [
    {"name": "cnn_lstm_top4_full", "channels": TOP4, "crop": "full", "augmentation": "none"},
    {"name": "cnn_lstm_all12_full", "channels": ALL12, "crop": "full", "augmentation": "none"},
    {"name": "cnn_lstm_top4_peak", "channels": TOP4, "crop": "peak", "augmentation": "none"},
    {"name": "cnn_lstm_all12_peak", "channels": ALL12, "crop": "peak", "augmentation": "none"},
    {"name": "cnn_lstm_top4_peak_channel_dropout", "channels": TOP4, "crop": "peak", "augmentation": "channel_dropout"},
]
# =========================


class CNNLSTMClassifier(nn.Module):
    def __init__(self, channels: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(hidden_size * 2, 32),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)              # batch, features, time
        x = x.transpose(1, 2)        # batch, time, features
        _, (h, _) = self.lstm(x)
        h = torch.cat([h[-2], h[-1]], dim=1)
        return self.head(h).squeeze(1)


def load_peak_stack(paths: list[Path], channels: list[int]) -> np.ndarray:
    xs = []
    for p in paths:
        x = load_csv12(p)
        score = np.abs(x[:, channels]).mean(axis=1)
        center = int(np.argmax(score))
        half = 500
        start = max(0, center - half)
        end = min(x.shape[0], start + 1000)
        start = max(0, end - 1000)
        y = resize_signal(x[start:end])[:, channels]
        xs.append(y.T)
    return np.stack(xs).astype(np.float32)


def load_data(paths: list[Path], channels: list[int], crop: str) -> np.ndarray:
    if crop == "full":
        return load_signal_stack(paths, channels)
    if crop == "peak":
        return load_peak_stack(paths, channels)
    raise ValueError(crop)


def channel_dropout(x: torch.Tensor, p: float = 0.50) -> torch.Tensor:
    y = x.clone()
    b, c, _ = y.shape
    for i in range(b):
        if torch.rand(1, device=x.device).item() < p:
            ch = int(torch.randint(0, c, (1,), device=x.device).item())
            y[i, ch, :] = 0.0
    return y


def train_one(model: nn.Module, train_loader, val_loader, out_dir: Path, augmentation: str) -> tuple[float, int]:
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if augmentation == "channel_dropout":
                xb = channel_dropout(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        val_probs = []
        val_true = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(float(loss_fn(logits, yb).item()))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_true.extend(yb.cpu().numpy().tolist())

        val_loss = float(np.mean(val_losses))
        threshold = tune_threshold(np.asarray(val_true), np.asarray(val_probs))
        append_epoch(out_dir / "epoch_log.csv", {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_f1_fixed_0_5": binary_metrics(np.asarray(val_true), np.asarray(val_probs), 0.5)["f1"],
            "val_f1_tuned": binary_metrics(np.asarray(val_true), np.asarray(val_probs), threshold)["f1"],
            "val_tuned_threshold": threshold,
            "learning_rate": opt.param_groups[0]["lr"],
        })

        scheduler.step(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    return best_val, best_epoch


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader(x, y, BATCH_SIZE, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for cfg in CONFIGS:
        for fold in FOLDS:
            train_paths, y_train = list_labeled(fold, "train")
            val_paths, y_val = list_labeled(fold, "val")
            test_paths, y_test = list_labeled(fold, "test")
            x_train = load_data(train_paths, cfg["channels"], cfg["crop"])
            x_val = load_data(val_paths, cfg["channels"], cfg["crop"])
            x_test = load_data(test_paths, cfg["channels"], cfg["crop"])
            x_train, x_val, x_test, scaler = normalize_train_val_test(x_train, x_val, x_test)

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / "08_cnn_lstm_binary" / cfg["name"] / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": "cnn_lstm_binary",
                    **cfg,
                    "fold": fold,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "patience": PATIENCE,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "normalization": scaler,
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })
                model = CNNLSTMClassifier(x_train.shape[1]).to(DEVICE)
                best_val, best_epoch = train_one(model, loader(x_train, y_train, BATCH_SIZE), loader(x_val, y_val, BATCH_SIZE, False), out_dir, cfg["augmentation"])
                model = CNNLSTMClassifier(x_train.shape[1]).to(DEVICE)
                model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
                val_prob = predict(model, x_val, y_val)
                test_prob = predict(model, x_test, y_test)
                metrics = {
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, val_prob, y_test, test_prob),
                }
                save_json(out_dir / "metrics.json", metrics)
                rows.append({
                    "config": cfg["name"],
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val,
                    "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                    "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"],
                    "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"],
                    "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"],
                    "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"],
                })
    save_json(OUT_ROOT / "08_cnn_lstm_binary" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
