#!/usr/bin/env python3
"""Experiment 24: signal transformations and ablation-combination tests.

This script keeps the test clean:
- 4-fold cross validation
- repeated runs from common_nn.SEED_RUNS
- train/validation/test separation is unchanged
- every run saves config, epoch log, metrics, and checkpoint

Transform tests use top-4 channels.
Ablation-combination tests change sensor groups while keeping the method fixed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy import signal
from torch import nn

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.signal_pipeline import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, FIXED_LENGTH, PEAK_WINDOW_ROWS,
    aggregate_file_probs, make_loader, normalize, predict_probs, resize_signal, train_model,
    peak_crop, rolling_energy,
)
from neural_net_test.scripts.common_nn import (
    SENSOR_1,
    SENSOR_2,
    SENSOR_3,
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    binary_metrics,
    list_labeled,
    load_csv12,
    save_json,
    set_seed,
    threshold_metrics,
)
from neural_net_test.scripts.run_advanced_binary_classification import AttentionCNN1D, InceptionNet1D

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EXPERIMENT_NAME = "24_transformation_ablation_tests"
FOLDS = [1, 2, 3, 4]
SLIDE_WINDOW_ROWS = 1000
SLIDE_STRIDE_ROWS = 500
WAVELET_SCALES = np.arange(1, 33)
# =========================

ALL12 = list(range(12))

TRANSFORM_TESTS = [
    {"name": "transform_raw_full_top4", "group": "transform", "kind": "raw_full", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "transform_fft_peak_top4", "group": "transform", "kind": "fft", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "transform_psd_peak_top4", "group": "transform", "kind": "psd", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "transform_stft_peak_top4", "group": "transform", "kind": "stft", "model": "cnn2d", "channels": TOP4_CHANNELS},
    {"name": "transform_envelope_peak_top4", "group": "transform", "kind": "envelope", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "transform_energy_peak_top4", "group": "transform", "kind": "energy", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "transform_derivative_peak_top4", "group": "transform", "kind": "derivative", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "transform_absolute_peak_top4", "group": "transform", "kind": "absolute", "model": "inception", "channels": TOP4_CHANNELS},
    {"name": "transform_multiview_peak_top4", "group": "transform", "kind": "multiview", "model": "inception", "channels": TOP4_CHANNELS},
]

ABLATION_COMBO_TESTS = [
    {"name": "ablation_attention_all12", "group": "ablation_attention", "kind": "peak", "model": "attention", "channels": ALL12},
    {"name": "ablation_attention_remove_sensor1", "group": "ablation_attention", "kind": "peak", "model": "attention", "channels": SENSOR_2 + SENSOR_3},
    {"name": "ablation_attention_remove_sensor2", "group": "ablation_attention", "kind": "peak", "model": "attention", "channels": SENSOR_1 + SENSOR_3},
    {"name": "ablation_attention_remove_sensor3", "group": "ablation_attention", "kind": "peak", "model": "attention", "channels": SENSOR_1 + SENSOR_2},
    {"name": "ablation_sliding_all12", "group": "ablation_sliding", "kind": "sliding", "model": "inception", "channels": ALL12},
    {"name": "ablation_sliding_remove_sensor1", "group": "ablation_sliding", "kind": "sliding", "model": "inception", "channels": SENSOR_2 + SENSOR_3},
    {"name": "ablation_sliding_remove_sensor2", "group": "ablation_sliding", "kind": "sliding", "model": "inception", "channels": SENSOR_1 + SENSOR_3},
    {"name": "ablation_sliding_remove_sensor3", "group": "ablation_sliding", "kind": "sliding", "model": "inception", "channels": SENSOR_1 + SENSOR_2},
]

TESTS = TRANSFORM_TESTS + ABLATION_COMBO_TESTS
SLIDING_CACHE: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, list[int], np.ndarray, np.ndarray, list[int], np.ndarray, np.ndarray, list[int], list[Path], list[Path], list[Path]]] = {}


def make_1d_transform(x: np.ndarray, channels: list[int], kind: str) -> np.ndarray:
    if kind == "raw_full":
        z = resize_signal(x, FIXED_LENGTH)[:, channels]
        return z.T.astype(np.float32)

    z = resize_signal(peak_crop(x, channels), FIXED_LENGTH)[:, channels]
    if kind == "peak":
        out = z
    elif kind == "fft":
        out = np.abs(np.fft.rfft(z, axis=0)).astype(np.float32)
    elif kind == "psd":
        psd = []
        for c in range(z.shape[1]):
            _, pxx = signal.welch(z[:, c], nperseg=128)
            psd.append(pxx.astype(np.float32))
        out = np.stack(psd, axis=1)
    elif kind == "envelope":
        out = np.abs(signal.hilbert(z, axis=0)).astype(np.float32)
    elif kind == "energy":
        out = rolling_energy(z)
    elif kind == "derivative":
        out = np.diff(z, axis=0, prepend=z[:1]).astype(np.float32)
    elif kind == "absolute":
        out = np.abs(z).astype(np.float32)
    elif kind == "multiview":
        envelope = np.abs(signal.hilbert(z, axis=0)).astype(np.float32)
        derivative = np.diff(z, axis=0, prepend=z[:1]).astype(np.float32)
        out = np.concatenate([z, envelope, derivative], axis=1)
    else:
        raise ValueError(kind)
    return out.T.astype(np.float32)


def make_2d_transform(x: np.ndarray, channels: list[int], kind: str) -> np.ndarray:
    z = resize_signal(peak_crop(x, channels), FIXED_LENGTH)[:, channels].T
    maps = []
    for ch in range(z.shape[0]):
        if kind == "stft":
            _, _, zz = signal.stft(z[ch], nperseg=64, noverlap=32)
            maps.append(np.log1p(np.abs(zz)).astype(np.float32))
        elif kind == "wavelet":
            zz = signal.cwt(z[ch], signal.ricker, WAVELET_SCALES)
            maps.append(np.log1p(np.abs(zz)).astype(np.float32))
        else:
            raise ValueError(kind)
    # Average channel maps into one image. This matches the earlier wavelet test.
    return np.mean(np.stack(maps, axis=0), axis=0)[None, :, :].astype(np.float32)


def load_transform_stack(paths: list[Path], channels: list[int], kind: str, model: str) -> np.ndarray:
    xs = []
    for p in paths:
        raw = load_csv12(p)
        if model == "cnn2d":
            xs.append(make_2d_transform(raw, channels, kind))
        else:
            xs.append(make_1d_transform(raw, channels, kind))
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
            windows.append(resize_signal(x[start:start + SLIDE_WINDOW_ROWS], FIXED_LENGTH)[:, channels].T)
    return np.stack(windows).astype(np.float32)


def load_window_stack(paths: list[Path], labels: np.ndarray, channels: list[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    xs, ys, ids = [], [], []
    for file_id, (p, y) in enumerate(zip(paths, labels)):
        wx = make_windows(load_csv12(p), channels)
        xs.append(wx)
        ys.extend([float(y)] * len(wx))
        ids.extend([file_id] * len(wx))
    return np.concatenate(xs, axis=0).astype(np.float32), np.asarray(ys, dtype=np.float32), ids


class CNN2D(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.30), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def make_model(model_name: str, channels: int) -> nn.Module:
    if model_name == "inception":
        return InceptionNet1D(channels, "gelu").to(DEVICE)
    if model_name == "attention":
        return AttentionCNN1D(channels, "gelu").to(DEVICE)
    if model_name == "cnn2d":
        return CNN2D().to(DEVICE)
    raise ValueError(model_name)


def run_regular(cfg: dict[str, object], fold: int, run_name: str, seed: int, out_dir: Path) -> dict[str, object]:
    train_paths, y_train = list_labeled(fold, "train")
    val_paths, y_val = list_labeled(fold, "val")
    test_paths, y_test = list_labeled(fold, "test")
    channels = list(cfg["channels"])
    train_x = load_transform_stack(train_paths, channels, str(cfg["kind"]), str(cfg["model"]))
    val_x = load_transform_stack(val_paths, channels, str(cfg["kind"]), str(cfg["model"]))
    test_x = load_transform_stack(test_paths, channels, str(cfg["kind"]), str(cfg["model"]))
    train_x, val_x, test_x, scaler = normalize(train_x, val_x, test_x)

    model = make_model(str(cfg["model"]), train_x.shape[1] if train_x.ndim == 3 else 1)
    best_val, best_epoch = train_model(model, make_loader(train_x, y_train, True), make_loader(val_x, y_val, False), out_dir)
    model = make_model(str(cfg["model"]), train_x.shape[1] if train_x.ndim == 3 else 1)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    val_prob = predict_probs(model, val_x, y_val)
    test_prob = predict_probs(model, test_x, y_test)
    metrics = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        **threshold_metrics(y_val, val_prob, y_test, test_prob),
    }
    save_run_files(out_dir, cfg, fold, run_name, seed, scaler, train_paths, val_paths, test_paths, metrics)
    return metrics


def run_sliding(cfg: dict[str, object], fold: int, run_name: str, seed: int, out_dir: Path) -> dict[str, object]:
    # Sliding windows are expensive to rebuild. Cache them per test/fold.
    # This does not change the experiment because the same windows are reused for each seed run.
    cache_key = (str(cfg["name"]), fold)
    if cache_key not in SLIDING_CACHE:
        train_paths, y_train_file = list_labeled(fold, "train")
        val_paths, y_val_file = list_labeled(fold, "val")
        test_paths, y_test_file = list_labeled(fold, "test")
        channels = list(cfg["channels"])
        train_x, y_train_win, train_ids = load_window_stack(train_paths, y_train_file, channels)
        val_x, y_val_win, val_ids = load_window_stack(val_paths, y_val_file, channels)
        test_x, y_test_win, test_ids = load_window_stack(test_paths, y_test_file, channels)
        SLIDING_CACHE[cache_key] = (
            train_x, y_train_win, train_ids,
            val_x, y_val_win, val_ids,
            test_x, y_test_win, test_ids,
            train_paths, val_paths, test_paths,
        )
    (
        train_x, y_train_win, train_ids,
        val_x, y_val_win, val_ids,
        test_x, y_test_win, test_ids,
        train_paths, val_paths, test_paths,
    ) = SLIDING_CACHE[cache_key]
    y_train_file = np.asarray([float(y_train_win[np.asarray(train_ids) == i][0]) for i in range(len(train_paths))], dtype=np.float32)
    y_val_file = np.asarray([float(y_val_win[np.asarray(val_ids) == i][0]) for i in range(len(val_paths))], dtype=np.float32)
    y_test_file = np.asarray([float(y_test_win[np.asarray(test_ids) == i][0]) for i in range(len(test_paths))], dtype=np.float32)
    train_x, val_x, test_x, scaler = normalize(train_x, val_x, test_x)
    model = make_model("inception", train_x.shape[1])
    best_val, best_epoch = train_model(model, make_loader(train_x, y_train_win, True), make_loader(val_x, y_val_win, False), out_dir)
    model = make_model("inception", train_x.shape[1])
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    val_prob_win = predict_probs(model, val_x, y_val_win)
    test_prob_win = predict_probs(model, test_x, y_test_win)
    val_prob_file = aggregate_file_probs(val_prob_win, val_ids, len(y_val_file))
    test_prob_file = aggregate_file_probs(test_prob_win, test_ids, len(y_test_file))
    metrics = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        **threshold_metrics(y_val_file, val_prob_file, y_test_file, test_prob_file),
        "val_window_level_fixed_0_5": binary_metrics(y_val_win, val_prob_win, 0.5),
        "test_window_level_fixed_0_5": binary_metrics(y_test_win, test_prob_win, 0.5),
    }
    save_run_files(out_dir, cfg, fold, run_name, seed, scaler, train_paths, val_paths, test_paths, metrics)
    return metrics


def save_run_files(out_dir: Path, cfg: dict[str, object], fold: int, run_name: str, seed: int, scaler: dict[str, object], train_paths: list[Path], val_paths: list[Path], test_paths: list[Path], metrics: dict[str, object]) -> None:
    save_json(out_dir / "config.json", {
        "experiment": EXPERIMENT_NAME,
        "test": cfg,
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
    save_json(out_dir / "metrics.json", metrics)


def load_existing_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    return json.loads(path.read_text())


def main() -> None:
    out_root = OUT_ROOT / EXPERIMENT_NAME
    summary_path = out_root / "summary.json"
    rows = load_existing_rows(summary_path)
    done = {(r["test"], int(r["fold"]), r["run"]) for r in rows}
    for cfg in TESTS:
        for fold in FOLDS:
            for run_name, seed in SEED_RUNS:
                key = (cfg["name"], fold, run_name)
                if key in done:
                    continue
                set_seed(seed)
                out_dir = out_root / str(cfg["name"]) / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                if cfg["kind"] == "sliding":
                    metrics = run_sliding(cfg, fold, run_name, seed, out_dir)
                else:
                    metrics = run_regular(cfg, fold, run_name, seed, out_dir)
                tm = metrics["test_tuned_threshold"]
                row = {
                    "test": cfg["name"],
                    "group": cfg["group"],
                    "kind": cfg["kind"],
                    "model": cfg["model"],
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_epoch": metrics["best_epoch"],
                    "best_val_loss": metrics["best_val_loss"],
                    **{f"test_{key}_fixed": metrics["test_fixed_0_5"][key]
                       for key in ("f1", "accuracy", "balanced_accuracy", "recall", "specificity")},
                    "threshold_tuned": tm["threshold"],
                    "test_f1_tuned": tm["f1"],
                    "test_accuracy_tuned": tm["accuracy"],
                    "test_balanced_accuracy_tuned": tm["balanced_accuracy"],
                    "test_recall_tuned": tm["recall"],
                    "test_specificity_tuned": tm["specificity"],
                    "test_roc_auc": tm["roc_auc"],
                    "test_pr_auc": tm["pr_auc"],
                }
                rows.append(row)
                save_json(summary_path, rows)
                print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
