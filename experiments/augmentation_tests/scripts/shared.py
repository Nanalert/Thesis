#!/usr/bin/env python3
"""Small helper functions used by the training scripts."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class NumpyDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.from_numpy(x.astype(np.float32, copy=False))
        self.y = torch.from_numpy(y.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_name: str) -> torch.device:
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_csv12(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=";", skip_header=1, dtype=np.float32)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] != 12:
        raise ValueError(f"Expected 12 columns in {path}, got {data.shape}")

    if np.isnan(data).any():
        medians = np.nanmedian(data, axis=0)
        row_ids, col_ids = np.where(np.isnan(data))
        data[row_ids, col_ids] = medians[col_ids]

    return data


def extract_file_features(signal: np.ndarray, demean: bool = True) -> np.ndarray:
    x = signal.astype(np.float32, copy=True)

    if demean:
        x = x - x.mean(axis=0, keepdims=True)

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    min_value = x.min(axis=0)
    max_value = x.max(axis=0)
    rms = np.sqrt((x * x).mean(axis=0))
    abs_mean = np.abs(x).mean(axis=0)
    abs_max = np.abs(x).max(axis=0)
    ptp = max_value - min_value

    features = np.concatenate(
        [mean, std, min_value, max_value, rms, abs_mean, abs_max, ptp],
        axis=0,
    )
    return features.astype(np.float32)


def fit_scaler(x: np.ndarray, method: str = "zscore", eps: float = 1e-6) -> dict[str, object]:
    method = method.lower().strip()

    if method == "zscore":
        mean = x.mean(axis=0).astype(np.float32)
        std = x.std(axis=0).astype(np.float32)
        std = np.where(std < eps, eps, std).astype(np.float32)
        return {"method": "zscore", "mean": mean, "std": std}

    if method == "minmax":
        min_value = x.min(axis=0).astype(np.float32)
        max_value = x.max(axis=0).astype(np.float32)
        denom = (max_value - min_value).astype(np.float32)
        denom = np.where(denom < eps, eps, denom).astype(np.float32)
        return {"method": "minmax", "min": min_value, "max": max_value, "denom": denom}

    raise ValueError(f"Unsupported normalization method: {method}")


def apply_scaler(x: np.ndarray, scaler: dict[str, object]) -> np.ndarray:
    method = str(scaler["method"]).lower()

    if method == "zscore":
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)
        return ((x - mean[None, :]) / std[None, :]).astype(np.float32, copy=False)

    if method == "minmax":
        min_value = np.asarray(scaler["min"], dtype=np.float32)
        denom = np.asarray(scaler["denom"], dtype=np.float32)
        return ((x - min_value[None, :]) / denom[None, :]).astype(np.float32, copy=False)

    raise ValueError(f"Unsupported scaler method in checkpoint: {method}")


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = y_true.astype(np.int64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    total = max(1, len(y_true))
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("No rows to write")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
