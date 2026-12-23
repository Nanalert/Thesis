#!/usr/bin/env python3
"""Experiment 20: research extension tests.

Tests requested methods:
- sensor/channel ablation
- full-range sliding-window file classifier
- wavelet-map CNN
- attention model

Rules kept:
- neural-network only
- 4-fold CV
- repeated seed runs from common_nn.SEED_RUNS
- config, epoch log, model checkpoint, metrics, and summary saved
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    SENSOR_1,
    SENSOR_2,
    SENSOR_3,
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
    save_json,
    set_seed,
    tune_threshold,
)
from neural_net_test.scripts.run_advanced_binary_classification import AttentionCNN1D, InceptionNet1D

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EXPERIMENT_NAME = "20_research_extension_tests"
FOLDS = [1, 2, 3, 4]
EPOCHS = 60
PATIENCE = 12
BATCH_SIZE = 8
LEARNING_RATE = 0.001
FIXED_LENGTH = 512
PEAK_WINDOW_ROWS = 1000
SLIDE_WINDOW_ROWS = 1000
SLIDE_STRIDE_ROWS = 500
WAVELET_SCALES = np.arange(1, 33)
# =========================

ALL12 = list(range(12))

TESTS = [
    # Ablation study: same Inception model, only channel group changes.
    {"name": "ablation_top4_baseline", "group": "ablation", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "ablation_all12", "group": "ablation", "model": "inception", "channels": ALL12},
    {"name": "ablation_remove_sensor1", "group": "ablation", "model": "inception", "channels": SENSOR_2 + SENSOR_3},
    {"name": "ablation_remove_sensor2", "group": "ablation", "model": "inception", "channels": SENSOR_1 + SENSOR_3},
    {"name": "ablation_remove_sensor3", "group": "ablation", "model": "inception", "channels": SENSOR_1 + SENSOR_2},
    {"name": "ablation_only_sensor1", "group": "ablation", "model": "inception", "channels": SENSOR_1},
    {"name": "ablation_only_sensor2", "group": "ablation", "model": "inception", "channels": SENSOR_2},
    {"name": "ablation_only_sensor3", "group": "ablation", "model": "inception", "channels": SENSOR_3},
    # Better window method.
    {"name": "sliding_window_top4_inception_meanmax", "group": "sliding_window", "model": "inception", "channels": TOP4_CHANNELS},
    # Wavelet input CNN.
    {"name": "wavelet_top4_cnn2d", "group": "wavelet", "model": "wavelet_cnn2d", "channels": TOP4_CHANNELS},
    # Attention model.
    {"name": "attention_top4_cnn", "group": "attention", "model": "attention", "channels": TOP4_CHANNELS},
]


def peak_center_crop(x: np.ndarray, channels: list[int]) -> np.ndarray:
    score = np.abs(x[:, channels]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return resize_signal(x[start:end], FIXED_LENGTH)


def load_peak_stack(paths: list[Path], channels: list[int]) -> np.ndarray:
    xs = []
    for p in paths:
        x = peak_center_crop(load_csv12(p), channels)
        xs.append(x[:, channels].T)
    return np.stack(xs).astype(np.float32)


def make_windows(x: np.ndarray, channels: list[int]) -> np.ndarray:
    windows = []
    if x.shape[0] <= SLIDE_WINDOW_ROWS:
        windows.append(resize_signal(x, FIXED_LENGTH)[:, channels].T)
    else:
        starts = list(range(0, x.shape[0] - SLIDE_WINDOW_ROWS + 1, SLIDE_STRIDE_ROWS))
        last = x.shape[0] - SLIDE_WINDOW_ROWS
        if starts[-1] != last:
            starts.append(last)
        for start in starts:
            end = start + SLIDE_WINDOW_ROWS
            windows.append(resize_signal(x[start:end], FIXED_LENGTH)[:, channels].T)
    return np.stack(windows).astype(np.float32)


def load_window_stack(paths: list[Path], labels: np.ndarray, channels: list[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    xs = []
    ys = []
    file_ids = []
    for file_id, (p, y) in enumerate(zip(paths, labels)):
        file_windows = make_windows(load_csv12(p), channels)
        xs.append(file_windows)
        ys.extend([float(y)] * len(file_windows))
        file_ids.extend([file_id] * len(file_windows))
    return np.concatenate(xs, axis=0).astype(np.float32), np.asarray(ys, dtype=np.float32), file_ids


def normalize_train_val_test(train: np.ndarray, val: np.ndarray, test: np.ndarray):
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = np.where(train.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, train.std(axis=(0, 2), keepdims=True))
    return ((train - mean) / std).astype(np.float32), ((val - mean) / std).astype(np.float32), ((test - mean) / std).astype(np.float32), {"method": "zscore_per_channel", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}


def normalize_windows(train: np.ndarray, val: np.ndarray, test: np.ndarray):
    return normalize_train_val_test(train, val, test)


def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
    return DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=shuffle)


class WaveletCNN2D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.GELU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.30), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def wavelet_map_one(x: np.ndarray) -> np.ndarray:
    # x shape: channels x time. Average channel scalograms into one image.
    maps = []
    for ch in range(x.shape[0]):
        coeff = signal.cwt(x[ch], signal.ricker, WAVELET_SCALES)
        maps.append(np.abs(coeff).astype(np.float32))
    img = np.mean(np.stack(maps, axis=0), axis=0)
    img = np.log1p(img)
    return img[None, :, :].astype(np.float32)


def to_wavelet_stack(raw: np.ndarray) -> np.ndarray:
    return np.stack([wavelet_map_one(x) for x in raw]).astype(np.float32)


def normalize_wavelet(train: np.ndarray, val: np.ndarray, test: np.ndarray):
    mean = float(train.mean())
    std = float(train.std()) if float(train.std()) >= 1e-6 else 1e-6
    return ((train - mean) / std).astype(np.float32), ((val - mean) / std).astype(np.float32), ((test - mean) / std).astype(np.float32), {"method": "global_zscore_wavelet", "mean": mean, "std": std}


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, out_dir: Path) -> tuple[float, int]:
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val = float("inf")
    best_epoch = 0
    stale = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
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
            "val_threshold": threshold,
        })

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    return best_val, best_epoch


def predict_probs(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in make_loader(x, y, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def aggregate_file_probs(window_probs: np.ndarray, file_ids: list[int], n_files: int) -> np.ndarray:
    out = []
    for file_id in range(n_files):
        p = window_probs[np.asarray(file_ids) == file_id]
        # Mean+max blend: mean is stable, max catches local events.
        out.append(float(0.5 * p.mean() + 0.5 * p.max()))
    return np.asarray(out, dtype=np.float32)


def make_model(kind: str, channels: int) -> nn.Module:
    if kind == "inception":
        return InceptionNet1D(channels, "gelu").to(DEVICE)
    if kind == "attention":
        return AttentionCNN1D(channels, "gelu").to(DEVICE)
    if kind == "wavelet_cnn2d":
        return WaveletCNN2D().to(DEVICE)
    raise ValueError(kind)


def prepare_regular(paths_train, y_train, paths_val, y_val, paths_test, y_test, channels, model_kind):
    train_raw = load_peak_stack(paths_train, channels)
    val_raw = load_peak_stack(paths_val, channels)
    test_raw = load_peak_stack(paths_test, channels)
    train_raw, val_raw, test_raw, scaler = normalize_train_val_test(train_raw, val_raw, test_raw)
    if model_kind == "wavelet_cnn2d":
        train_x = to_wavelet_stack(train_raw)
        val_x = to_wavelet_stack(val_raw)
        test_x = to_wavelet_stack(test_raw)
        train_x, val_x, test_x, w_scaler = normalize_wavelet(train_x, val_x, test_x)
        scaler = {"raw_scaler": scaler, "wavelet_scaler": w_scaler}
    else:
        train_x, val_x, test_x = train_raw, val_raw, test_raw
    return train_x, val_x, test_x, scaler


def run_regular(test_cfg: dict[str, object], fold: int, run_name: str, seed: int, out_dir: Path) -> dict[str, object]:
    train_paths, y_train = list_labeled(fold, "train")
    val_paths, y_val = list_labeled(fold, "val")
    test_paths, y_test = list_labeled(fold, "test")
    channels = list(test_cfg["channels"])
    train_x, val_x, test_x, scaler = prepare_regular(train_paths, y_train, val_paths, y_val, test_paths, y_test, channels, str(test_cfg["model"]))

    model = make_model(str(test_cfg["model"]), train_x.shape[1] if train_x.ndim == 3 else len(channels))
    best_val, best_epoch = train_model(model, make_loader(train_x, y_train, True), make_loader(val_x, y_val, False), out_dir)
    model = make_model(str(test_cfg["model"]), train_x.shape[1] if train_x.ndim == 3 else len(channels))
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    val_prob = predict_probs(model, val_x, y_val)
    test_prob = predict_probs(model, test_x, y_test)

    save_json(out_dir / "config.json", {
        "experiment": EXPERIMENT_NAME,
        "test": test_cfg,
        "fold": fold,
        "run": run_name,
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
    metrics = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        **threshold_metrics(y_val, val_prob, y_test, test_prob),
    }
    save_json(out_dir / "metrics.json", metrics)
    return metrics


def run_sliding(test_cfg: dict[str, object], fold: int, run_name: str, seed: int, out_dir: Path) -> dict[str, object]:
    train_paths, y_train_file = list_labeled(fold, "train")
    val_paths, y_val_file = list_labeled(fold, "val")
    test_paths, y_test_file = list_labeled(fold, "test")
    channels = list(test_cfg["channels"])

    train_x, y_train_win, train_ids = load_window_stack(train_paths, y_train_file, channels)
    val_x, y_val_win, val_ids = load_window_stack(val_paths, y_val_file, channels)
    test_x, y_test_win, test_ids = load_window_stack(test_paths, y_test_file, channels)
    train_x, val_x, test_x, scaler = normalize_windows(train_x, val_x, test_x)

    model = make_model("inception", train_x.shape[1])
    best_val, best_epoch = train_model(model, make_loader(train_x, y_train_win, True), make_loader(val_x, y_val_win, False), out_dir)
    model = make_model("inception", train_x.shape[1])
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))

    val_win_prob = predict_probs(model, val_x, y_val_win)
    test_win_prob = predict_probs(model, test_x, y_test_win)
    val_file_prob = aggregate_file_probs(val_win_prob, val_ids, len(y_val_file))
    test_file_prob = aggregate_file_probs(test_win_prob, test_ids, len(y_test_file))

    save_json(out_dir / "config.json", {
        "experiment": EXPERIMENT_NAME,
        "test": test_cfg,
        "fold": fold,
        "run": run_name,
        "seed": seed,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "window_rows": SLIDE_WINDOW_ROWS,
        "stride_rows": SLIDE_STRIDE_ROWS,
        "aggregation": "0.5_mean_probability_plus_0.5_max_probability",
        "normalization": scaler,
        "train_files": [p.name for p in train_paths],
        "val_files": [p.name for p in val_paths],
        "test_files": [p.name for p in test_paths],
    })
    metrics = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        **threshold_metrics(y_val_file, val_file_prob, y_test_file, test_file_prob),
        "val_window_level_fixed_0_5": binary_metrics(y_val_win, val_win_prob, 0.5),
        "test_window_level_fixed_0_5": binary_metrics(y_test_win, test_win_prob, 0.5),
    }
    save_json(out_dir / "metrics.json", metrics)
    return metrics


def main() -> None:
    rows = []
    for test_cfg in TESTS:
        for fold in FOLDS:
            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / EXPERIMENT_NAME / str(test_cfg["name"]) / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                if test_cfg["group"] == "sliding_window":
                    metrics = run_sliding(test_cfg, fold, run_name, seed, out_dir)
                else:
                    metrics = run_regular(test_cfg, fold, run_name, seed, out_dir)
                tm = metrics["test_tuned_threshold"]
                rows.append({
                    "test": test_cfg["name"],
                    "group": test_cfg["group"],
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_epoch": metrics["best_epoch"],
                    "best_val_loss": metrics["best_val_loss"],
                    "test_f1_tuned": tm["f1"],
                    "test_accuracy_tuned": tm["accuracy"],
                    "test_balanced_accuracy_tuned": tm["balanced_accuracy"],
                    "test_recall_tuned": tm["recall"],
                    "test_specificity_tuned": tm["specificity"],
                    "test_roc_auc": tm["roc_auc"],
                    "test_pr_auc": tm["pr_auc"],
                })
                save_json(OUT_ROOT / EXPERIMENT_NAME / "summary.json", rows)
                print(json.dumps(rows[-1], indent=2))

    save_json(OUT_ROOT / EXPERIMENT_NAME / "summary.json", rows)


if __name__ == "__main__":
    main()
