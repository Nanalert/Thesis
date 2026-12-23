#!/usr/bin/env python3
"""Shared helpers for neural-network-only experiments."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

if __package__:
    from .project_paths import OUT_ROOT
else:
    from project_paths import OUT_ROOT

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIXED_LENGTH = 512
CHANNELS = 12
CHANNEL_NAMES = tuple(
    f"Sensor {sensor} ({position}), {axis}"
    for sensor, position in ((3, "far"), (2, "middle"), (1, "near"))
    for axis in ("X", "Y1", "Y2", "Z")
)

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
