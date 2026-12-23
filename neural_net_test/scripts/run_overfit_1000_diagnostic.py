#!/usr/bin/env python3
"""1000-epoch overfitting diagnostic for key neural-network experiments.

This is not another full grid search. It checks representative/best settings from
previous experiments and records where validation loss stops improving.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    resize_signal,
    DEVICE,
    OUT_ROOT,
    TOP4_CHANNELS,
    CNNAutoencoder,
    ChannelReconstructionCNN,
    append_epoch,
    basic_features,
    binary_metrics,
    list_all_split_files,
    list_labeled,
    list_unlabeled,
    load_csv12,
    load_signal_stack,
    loader,
    normalize_by_train,
    normalize_train_val_test,
    regression_metrics,
    save_json,
    set_seed,
    tune_threshold,
    threshold_metrics,
)
from neural_net_test.scripts.run_advanced_binary_classification import InceptionNet1D

EPOCHS = 1000
BATCH_SIZE = 8
LEARNING_RATE = 0.001
FOLDS = [1, 2, 3, 4]
SEED = 42
RUN_NAME = "seed_42_1000_epoch"
OUT_DIR = OUT_ROOT / "07_overfit_1000_diagnostic"

TOP4 = TOP4_CHANNELS
ALL12 = list(range(12))
OTHER8 = [i for i in range(12) if i not in TOP4_CHANNELS]
TOP4_TARGET = TOP4_CHANNELS


class MLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def crop_peak(path: Path, channels: list[int]) -> np.ndarray:
    x = load_csv12(path)
    score = np.abs(x[:, channels]).mean(axis=1)
    center = int(np.argmax(score))
    half = 500
    start = max(0, center - half)
    end = min(x.shape[0], start + 1000)
    start = max(0, end - 1000)
    return resize_signal(x[start:end])[:, channels].T.astype(np.float32)


def load_peak_stack(paths: list[Path], channels: list[int]) -> np.ndarray:
    return np.stack([crop_peak(p, channels) for p in paths]).astype(np.float32)


def make_feature_data(fold: int, channels: list[int], crop: str):
    train_paths, y_train = list_labeled(fold, "train")
    val_paths, y_val = list_labeled(fold, "val")
    test_paths, y_test = list_labeled(fold, "test")
    if crop == "peak":
        x_train = load_peak_stack(train_paths, channels)
        x_val = load_peak_stack(val_paths, channels)
        x_test = load_peak_stack(test_paths, channels)
    else:
        x_train = load_signal_stack(train_paths, channels)
        x_val = load_signal_stack(val_paths, channels)
        x_test = load_signal_stack(test_paths, channels)
    x_train, x_val, x_test, scaler = normalize_train_val_test(x_train, x_val, x_test)
    f_train = basic_features(x_train)
    f_val = basic_features(x_val)
    f_test = basic_features(x_test)
    mean = f_train.mean(axis=0, keepdims=True)
    std = np.where(f_train.std(axis=0, keepdims=True) < 1e-6, 1e-6, f_train.std(axis=0, keepdims=True))
    return ((f_train - mean) / std).astype(np.float32), ((f_val - mean) / std).astype(np.float32), ((f_test - mean) / std).astype(np.float32), y_train, y_val, y_test, scaler


def channel_dropout(x: torch.Tensor, p: float = 0.50) -> torch.Tensor:
    y = x.clone()
    b, c, _ = y.shape
    for i in range(b):
        if torch.rand(1, device=x.device).item() < p:
            ch = int(torch.randint(0, c, (1,), device=x.device).item())
            y[i, ch, :] = 0.0
    return y


def train_binary(model, x_train, y_train, x_val, y_val, out_dir: Path, raw_aug: str = "none"):
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = loader(x_train, y_train, BATCH_SIZE, True)
    val_loader = loader(x_val, y_val, BATCH_SIZE, False)
    best_val = float("inf")
    best_epoch = 0
    train_at_best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if raw_aug == "channel_dropout":
                xb = channel_dropout(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))
        model.eval()
        val_losses, val_probs, val_true = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(float(loss_fn(logits, yb).item()))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_true.extend(yb.cpu().numpy().tolist())
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        threshold = tune_threshold(np.asarray(val_true), np.asarray(val_probs))
        append_epoch(out_dir / "epoch_log.csv", {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_f1_tuned": binary_metrics(np.asarray(val_true), np.asarray(val_probs), threshold)["f1"],
            "val_threshold": threshold,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            train_at_best = train_loss
            torch.save(model.state_dict(), out_dir / "model.pt")
    return {"best_val_loss": best_val, "best_epoch": best_epoch, "train_loss_at_best_epoch": train_at_best, "overfit_starts_after_epoch": best_epoch}


def evaluate_binary(model, x_val, y_val, x_test, y_test):
    model.eval()
    val_probs, test_probs = [], []
    with torch.no_grad():
        for xb, _ in loader(x_val, y_val, BATCH_SIZE, False):
            val_probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
        for xb, _ in loader(x_test, y_test, BATCH_SIZE, False):
            test_probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return threshold_metrics(y_val, np.asarray(val_probs), y_test, np.asarray(test_probs))


def run_binary_feature(name: str, fold: int, channels: list[int], crop: str):
    set_seed(SEED)
    out_dir = OUT_DIR / name / f"fold_{fold:02d}" / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    x_train, x_val, x_test, y_train, y_val, y_test, scaler = make_feature_data(fold, channels, crop)
    model = MLP(x_train.shape[1]).to(DEVICE)
    save_json(out_dir / "config.json", {"name": name, "fold": fold, "seed": SEED, "epochs": EPOCHS, "channels": channels, "crop": crop, "model": "MLP features", "normalization": scaler})
    train_info = train_binary(model, x_train, y_train, x_val, y_val, out_dir)
    model = MLP(x_train.shape[1]).to(DEVICE)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    metrics = {**train_info, **evaluate_binary(model, x_val, y_val, x_test, y_test)}
    save_json(out_dir / "metrics.json", metrics)
    return {"experiment": name, "fold": fold, **metrics, "test_f1": metrics["test_tuned_threshold"]["f1"]}


def run_inception(name: str, fold: int, aug: str = "none"):
    set_seed(SEED)
    out_dir = OUT_DIR / name / f"fold_{fold:02d}" / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    train_paths, y_train = list_labeled(fold, "train")
    val_paths, y_val = list_labeled(fold, "val")
    test_paths, y_test = list_labeled(fold, "test")
    x_train = load_signal_stack(train_paths, TOP4)
    x_val = load_signal_stack(val_paths, TOP4)
    x_test = load_signal_stack(test_paths, TOP4)
    x_train, x_val, x_test, scaler = normalize_train_val_test(x_train, x_val, x_test)
    model = InceptionNet1D(x_train.shape[1], "gelu").to(DEVICE)
    save_json(out_dir / "config.json", {"name": name, "fold": fold, "seed": SEED, "epochs": EPOCHS, "channels": TOP4, "model": "Inception 1D-CNN", "augmentation": aug, "normalization": scaler})
    train_info = train_binary(model, x_train, y_train, x_val, y_val, out_dir, raw_aug=aug)
    model = InceptionNet1D(x_train.shape[1], "gelu").to(DEVICE)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    metrics = {**train_info, **evaluate_binary(model, x_val, y_val, x_test, y_test)}
    save_json(out_dir / "metrics.json", metrics)
    return {"experiment": name, "fold": fold, **metrics, "test_f1": metrics["test_tuned_threshold"]["f1"]}


def train_reconstruction(model, x_train, x_val, out_dir: Path, target_train=None, target_val=None):
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    if target_train is None:
        train_ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32))
        val_ds = TensorDataset(torch.tensor(x_val, dtype=torch.float32))
    else:
        train_ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(target_train, dtype=torch.float32))
        val_ds = TensorDataset(torch.tensor(x_val, dtype=torch.float32), torch.tensor(target_val, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    best_val = float("inf")
    best_epoch = 0
    train_at_best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            if target_train is None:
                xb = batch[0].to(DEVICE); yb = xb
            else:
                xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                if target_val is None:
                    xb = batch[0].to(DEVICE); yb = xb
                else:
                    xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
                val_losses.append(float(loss_fn(model(xb), yb).item()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        append_epoch(out_dir / "epoch_log.csv", {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            train_at_best = train_loss
            torch.save(model.state_dict(), out_dir / "model.pt")
    return {"best_val_loss": best_val, "best_epoch": best_epoch, "train_loss_at_best_epoch": train_at_best, "overfit_starts_after_epoch": best_epoch}


def run_self_supervised(name: str, fold: int, data_mode: str):
    set_seed(SEED)
    out_dir = OUT_DIR / name / f"fold_{fold:02d}" / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list_unlabeled(fold) if data_mode == "unlabeled_only" else list_all_split_files(fold, include_test=True)
    x = load_signal_stack(paths, TOP4)
    order = np.random.default_rng(42).permutation(len(x))
    split = max(1, int(len(x) * 0.8))
    x_train_raw, x_val_raw = x[order[:split]], x[order[split:]]
    x_train, x_val, scaler = normalize_by_train(x_train_raw, x_val_raw)
    model = CNNAutoencoder(x_train.shape[1]).to(DEVICE)
    save_json(out_dir / "config.json", {"name": name, "fold": fold, "seed": SEED, "epochs": EPOCHS, "data_mode": data_mode, "model": "CNN autoencoder", "normalization": scaler})
    train_info = train_reconstruction(model, x_train, x_val, out_dir)
    model = CNNAutoencoder(x_train.shape[1]).to(DEVICE)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x_val, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    metrics = {**train_info, "val_reconstruction_metrics": regression_metrics(x_val, pred)}
    save_json(out_dir / "metrics.json", metrics)
    return {"experiment": name, "fold": fold, **metrics, "test_f1": None}


def run_channel_reconstruct(name: str, fold: int):
    set_seed(SEED)
    out_dir = OUT_DIR / name / f"fold_{fold:02d}" / RUN_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = list_all_split_files(fold, include_test=False)
    x = load_signal_stack(paths, None)
    order = np.random.default_rng(42).permutation(len(x))
    split = max(1, int(len(x) * 0.8))
    train_raw, val_raw = x[order[:split]], x[order[split:]]
    train_all, val_all, scaler = normalize_by_train(train_raw, val_raw)
    x_train, y_train = train_all[:, OTHER8, :], train_all[:, TOP4_TARGET, :]
    x_val, y_val = val_all[:, OTHER8, :], val_all[:, TOP4_TARGET, :]
    model = ChannelReconstructionCNN(x_train.shape[1], y_train.shape[1]).to(DEVICE)
    save_json(out_dir / "config.json", {"name": name, "fold": fold, "seed": SEED, "epochs": EPOCHS, "task": "predict_top4_from_other8", "model": "CNN reconstruction", "normalization": scaler})
    train_info = train_reconstruction(model, x_train, x_val, out_dir, y_train, y_val)
    model = ChannelReconstructionCNN(x_train.shape[1], y_train.shape[1]).to(DEVICE)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x_val, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    metrics = {**train_info, "val_reconstruction_metrics": regression_metrics(y_val, pred)}
    save_json(out_dir / "metrics.json", metrics)
    return {"experiment": name, "fold": fold, **metrics, "test_f1": None}


def main() -> None:
    rows = []
    for fold in FOLDS:
        rows.append(run_binary_feature("binary_mlp_baseline_top4", fold, TOP4, "full"))
        rows.append(run_binary_feature("binary_mlp_peak_centered_top4", fold, TOP4, "peak"))
        rows.append(run_binary_feature("binary_mlp_all12", fold, ALL12, "full"))
        rows.append(run_inception("advanced_inception_gelu_no_aug", fold, "none"))
        rows.append(run_inception("augmentation_channel_dropout_inception", fold, "channel_dropout"))
        rows.append(run_self_supervised("self_supervised_cnn_autoencoder_unlabeled", fold, "unlabeled_only"))
        rows.append(run_self_supervised("self_supervised_cnn_autoencoder_all128", fold, "all128"))
        rows.append(run_channel_reconstruct("channel_reconstruct_top4_from_other8_cnn", fold))
    save_json(OUT_DIR / "summary.json", rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
