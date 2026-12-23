#!/usr/bin/env python3
"""Shared helpers for neural-network-only experiments."""

from __future__ import annotations

import csv
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

if __package__:
    from .project_paths import PROJECT as ROOT, OUT_ROOT
else:
    from project_paths import PROJECT as ROOT, OUT_ROOT

SPLIT_ROOT = ROOT / "split" / "cv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIXED_LENGTH = 512
CHANNELS = 12
# Historical exploratory ranking uses one-based IDs, not NumPy column indices.
# Never use this ranking to select inputs for a date-held-out evaluation.
RANKED_CHANNELS = [n - 1 for n in (3, 8, 7, 10, 2, 11, 4, 12, 1, 5, 9, 6)]
TOP4_CHANNELS = RANKED_CHANNELS[:4]
CHANNEL_NAMES = tuple(
    f"Sensor {sensor} ({position}), {axis}"
    for sensor, position in ((3, "far"), (2, "middle"), (1, "near"))
    for axis in ("X", "Y1", "Y2", "Z")
)

# The CSV starts at the far sensor, not the near one.
SENSOR_1 = [8, 9, 10, 11]
SENSOR_2 = [4, 5, 6, 7]
SENSOR_3 = [0, 1, 2, 3]

SEED_RUNS = [
    ("same_seed_run_01", 42),
    ("different_seed_run_01", 101),
    ("different_seed_run_02", 102),
    ("different_seed_run_03", 103),
    ("different_seed_run_04", 104),
    ("different_seed_run_05", 105),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def append_epoch(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and row.get("epoch") != 1
    with path.open("a" if exists else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_csv12(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig") as src:
        header = tuple(field.strip() for field in src.readline().split(";"))
        if header != CHANNEL_NAMES:
            raise ValueError(f"Unexpected sensor/axis order in {path}: {header}")
        x = np.genfromtxt(src, delimiter=";", dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.shape[1] != CHANNELS:
        raise ValueError(f"Expected 12 channels in {path}, got {x.shape}")
    if np.isnan(x).any():
        med = np.nanmedian(x, axis=0)
        rows, cols = np.where(np.isnan(x))
        x[rows, cols] = med[cols]
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"Missing or non-finite signal in {path}")
    return x


def resize_signal(x: np.ndarray, length: int = FIXED_LENGTH) -> np.ndarray:
    old_idx = np.linspace(0.0, 1.0, x.shape[0], dtype=np.float32)
    new_idx = np.linspace(0.0, 1.0, length, dtype=np.float32)
    out = np.zeros((length, x.shape[1]), dtype=np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(new_idx, old_idx, x[:, c]).astype(np.float32)
    return out


def normalize_train_val_test(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[float]]]:
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1e-6, std)
    scaler = {"method": "zscore_per_channel", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}
    return ((train - mean) / std).astype(np.float32), ((val - mean) / std).astype(np.float32), ((test - mean) / std).astype(np.float32), scaler


def normalize_by_train(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1e-6, std)
    scaler = {"method": "zscore_per_channel", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}
    return ((train - mean) / std).astype(np.float32), ((other - mean) / std).astype(np.float32), scaler


@lru_cache(maxsize=1)
def _readme_labels():
    from scripts.build_metadata import readme_labels
    return readme_labels()


def list_labeled(fold: int, split: str) -> tuple[list[Path], np.ndarray]:
    base = SPLIT_ROOT / f"fold_{fold:02d}" / split
    # Keep the original file rotation, but ignore the old label_0/1 assignments.
    labels = _readme_labels()
    paths = sorted(base.glob("label_*/*.csv"), key=lambda p: p.name)
    if not paths or any(p.stem not in labels for p in paths):
        raise ValueError(f"Missing files or unknown labels in {base}")
    return paths, np.asarray([labels[p.stem] for p in paths], dtype=np.float32)


def list_unlabeled(fold: int) -> list[Path]:
    return sorted((SPLIT_ROOT / f"fold_{fold:02d}" / "train_unlabeled").glob("*.csv"))


def list_all_split_files(fold: int, include_test: bool = False) -> list[Path]:
    fold_dir = SPLIT_ROOT / f"fold_{fold:02d}"
    splits = ["train", "val", "train_unlabeled"]
    if include_test:
        splits.append("test")
    files: list[Path] = []
    for split in splits:
        for p in sorted((fold_dir / split).rglob("*.csv")):
            files.append(p)
    return files


def load_signal_stack(paths: list[Path], channels: list[int] | None = None) -> np.ndarray:
    xs = []
    for p in paths:
        x = resize_signal(load_csv12(p))
        if channels is not None:
            x = x[:, channels]
        xs.append(x.T)  # torch Conv1d wants channels x time
    return np.stack(xs).astype(np.float32)


def basic_features(x: np.ndarray) -> np.ndarray:
    # x shape: samples, channels, time
    mean = x.mean(axis=2)
    std = x.std(axis=2)
    amin = x.min(axis=2)
    amax = x.max(axis=2)
    rms = np.sqrt((x * x).mean(axis=2))
    abs_mean = np.abs(x).mean(axis=2)
    abs_max = np.abs(x).max(axis=2)
    ptp = amax - amin
    return np.concatenate([mean, std, amin, amax, rms, abs_mean, abs_max, ptp], axis=1).astype(np.float32)


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray | None = None) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = None if y is None else torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.x[idx]
        return self.x[idx], self.y[idx]


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = basic_features(x.detach().cpu().numpy())
            x = torch.tensor(x, dtype=torch.float32, device=next(self.parameters()).device)
        return self.net(x).squeeze(1)


class CNN1DClassifier(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=9, padding=4), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=5, padding=2), nn.BatchNorm1d(96), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class TinyInceptionClassifier(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.b1 = nn.Conv1d(channels, 24, kernel_size=3, padding=1)
        self.b2 = nn.Conv1d(channels, 24, kernel_size=9, padding=4)
        self.b3 = nn.Conv1d(channels, 24, kernel_size=21, padding=10)
        self.head = nn.Sequential(nn.BatchNorm1d(72), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(72, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)).squeeze(1)


class DenseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Linear(256, latent_dim), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Linear(256, input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        z = self.encoder(x.reshape(shape[0], -1))
        return self.decoder(z).reshape(shape)


class CNNAutoencoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(channels, 32, 9, padding=4), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(64, 32, 7, padding=3), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(32, channels, 9, padding=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ChannelReconstructionCNN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, 9, padding=4), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 32, 5, padding=2), nn.ReLU(),
            nn.Conv1d(32, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def binary_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float | list[list[int]]]:
    y_true = y_true.astype(int)
    pred = (prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    out: dict[str, float | list[list[int]]] = {
        "accuracy": float(acc), "precision": float(prec), "recall": float(rec), "specificity": float(spec),
        "balanced_accuracy": float((rec + spec) / 2), "f1": float(f1), "threshold": float(threshold),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
    if len(set(y_true.tolist())) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
        out["pr_auc"] = float(average_precision_score(y_true, prob))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    return out


def tune_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    # Same 91 thresholds, taking the first maximum. No need to compute
    # every other metric 91 times per epoch.
    thresholds = np.linspace(0.05, 0.95, 91)
    pred = prob[None, :] >= thresholds.astype(prob.dtype if prob.dtype.kind == "f" else float)[:, None]
    positives = y_true == 1
    tp = np.count_nonzero(pred & positives, axis=1)
    scores = 2 * tp / np.maximum(1, pred.sum(axis=1) + positives.sum())
    return float(thresholds[np.argmax(scores)])


def threshold_metrics(y_val, val_prob, y_test, test_prob):
    """Select the second threshold on validation only. Score the same predictions twice."""
    tuned = tune_threshold(y_val, val_prob)
    return {
        "val_fixed_0_5": binary_metrics(y_val, val_prob, 0.5),
        "test_fixed_0_5": binary_metrics(y_test, test_prob, 0.5),
        "val_tuned_threshold": binary_metrics(y_val, val_prob, tuned),
        "test_tuned_threshold": binary_metrics(y_test, test_prob, tuned),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    yt = y_true.reshape(-1).astype(np.float64)
    yp = y_pred.reshape(-1).astype(np.float64)
    err = yp - yt
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(math.sqrt(mse))
    denom = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 1e-12 else float("nan")
    corr = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yt) > 1e-12 and np.std(yp) > 1e-12 else float("nan")
    return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2, "pearson_corr": corr}


def loader(x: np.ndarray, y: np.ndarray | None = None, batch_size: int = 16, shuffle: bool = True) -> DataLoader:
    return DataLoader(ArrayDataset(x, y), batch_size=batch_size, shuffle=shuffle)
