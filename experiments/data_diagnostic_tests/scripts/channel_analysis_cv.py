#!/usr/bin/env python3
"""Train one small CV model per channel to estimate channel usefulness."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

PROJECT = Path(__file__).resolve().parents[3]

from neural_net_test.scripts.common_nn import CHANNEL_NAMES
from experiments.data_diagnostic_tests.scripts.plot_helpers import save_f1_plot, save_history_csv, save_loss_plot
from experiments.data_diagnostic_tests.scripts.shared import (
    NumpyDataset,
    apply_scaler,
    choose_device,
    compute_binary_metrics,
    fit_scaler,
    load_csv12,
    set_seed,
)

# =========================
# CONFIG
# =========================
CV_SPLIT_DIR = PROJECT / "split/cv"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "channel_analysis_v2"

SEED = 42
EPOCHS = 150
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 5e-4
THRESHOLD = 0.4
USE_EARLY_STOP = True
EARLY_STOP_PATIENCE = 25
DEVICE = "auto"
SCALER_METHOD = "zscore"
NUM_CHANNELS = 12
# =========================


class SmallMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def channel_features(signal: np.ndarray, channel_idx: int) -> np.ndarray:
    x = signal[:, channel_idx : channel_idx + 1].astype(np.float32, copy=True)
    x = x - x.mean(axis=0, keepdims=True)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    min_value = x.min(axis=0)
    max_value = x.max(axis=0)
    rms = np.sqrt((x * x).mean(axis=0))
    abs_mean = np.abs(x).mean(axis=0)
    abs_max = np.abs(x).max(axis=0)
    ptp = max_value - min_value
    return np.concatenate([mean, std, min_value, max_value, rms, abs_mean, abs_max, ptp], axis=0).astype(np.float32)


def load_split(split_dir: Path, split_name: str, channel_idx: int) -> tuple[np.ndarray, np.ndarray]:
    x_list = []
    y_list = []
    for label in (0, 1):
        label_dir = split_dir / split_name / f"label_{label}"
        if not label_dir.exists():
            continue
        for csv_path in sorted(label_dir.glob("*.csv")):
            x_list.append(channel_features(load_csv12(csv_path), channel_idx))
            y_list.append(float(label))
    return np.stack(x_list, axis=0).astype(np.float32), np.asarray(y_list, dtype=np.float32)


@torch.no_grad()
def predict_probs(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = []
    for start in range(0, x.shape[0], batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        outputs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0,), dtype=np.float32)


def eval_loss(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            loss = loss_fn(model(xb), yb)
            total_loss += float(loss.item()) * xb.size(0)
            total_items += xb.size(0)
    return total_loss / max(1, total_items)


def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * xb.size(0)
        total_items += xb.size(0)
    return total_loss / max(1, total_items)


def summarize_metrics(metric_list: list[dict[str, float]]) -> dict[str, float]:
    summary = {}
    for key in metric_list[0].keys():
        values = [float(item[key]) for item in metric_list]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary


def train_one_fold(channel_idx: int, fold_dir: Path, run_dir: Path, device: torch.device) -> dict[str, dict[str, float]]:
    train_x_raw, train_y = load_split(fold_dir, "train", channel_idx)
    val_x_raw, val_y = load_split(fold_dir, "val", channel_idx)
    test_x_raw, test_y = load_split(fold_dir, "test", channel_idx)

    scaler = fit_scaler(train_x_raw, method=SCALER_METHOD)
    train_x = apply_scaler(train_x_raw, scaler)
    val_x = apply_scaler(val_x_raw, scaler)
    test_x = apply_scaler(test_x_raw, scaler)

    model = SmallMLP(train_x.shape[1]).to(device)
    train_loader = DataLoader(NumpyDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(NumpyDataset(val_x, val_y), batch_size=BATCH_SIZE, shuffle=False)

    positive_count = float(train_y.sum())
    negative_count = float(len(train_y) - positive_count)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negative_count / max(1.0, positive_count)], device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_val_loss = math.inf
    patience = 0
    best_model_path = run_dir / "best_model.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = eval_loss(model, val_loader, loss_fn, device)
        val_metrics = compute_binary_metrics(val_y, predict_probs(model, val_x, BATCH_SIZE, device), threshold=THRESHOLD)
        history.append({"epoch": float(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss), "val_f1": float(val_metrics["f1"])})
        improved = (val_metrics["f1"] > best_f1) or (val_metrics["f1"] == best_f1 and val_loss < best_val_loss)
        if improved:
            best_f1 = float(val_metrics["f1"])
            best_val_loss = float(val_loss)
            patience = 0
            torch.save({"model_state_dict": model.state_dict()}, best_model_path)
        else:
            patience += 1
        if USE_EARLY_STOP and patience >= EARLY_STOP_PATIENCE:
            break

    model.load_state_dict(torch.load(best_model_path, map_location=device)["model_state_dict"])
    metrics = {
        "train": compute_binary_metrics(train_y, predict_probs(model, train_x, BATCH_SIZE, device), threshold=THRESHOLD),
        "val": compute_binary_metrics(val_y, predict_probs(model, val_x, BATCH_SIZE, device), threshold=THRESHOLD),
        "test": compute_binary_metrics(test_y, predict_probs(model, test_x, BATCH_SIZE, device), threshold=THRESHOLD),
    }

    save_history_csv(run_dir / "history.csv", history)
    save_loss_plot(run_dir / "loss_curve.png", history)
    save_f1_plot(run_dir / "val_f1_curve.png", history)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    set_seed(SEED)
    device = choose_device(DEVICE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_dirs = sorted(path for path in CV_SPLIT_DIR.glob("fold_*") if path.is_dir())

    channel_rows = []
    time_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

    for channel_idx in range(NUM_CHANNELS):
        channel_name = f"channel_{channel_idx + 1:02d}"
        channel_dir = OUTPUT_DIR / channel_name / f"{time_tag}_{channel_name}"
        channel_dir.mkdir(parents=True, exist_ok=False)

        all_metrics = {}
        grouped_val = []
        for fold_dir in fold_dirs:
            fold_run_dir = channel_dir / fold_dir.name
            fold_run_dir.mkdir(parents=True, exist_ok=False)
            metrics = train_one_fold(channel_idx, fold_dir, fold_run_dir, device)
            all_metrics[fold_dir.name] = metrics
            grouped_val.append(metrics["val"])

        summary = summarize_metrics(grouped_val)
        overall = {
            "accuracy_mean": summary.get("accuracy_mean"),
            "precision_mean": summary.get("precision_mean"),
            "recall_mean": summary.get("recall_mean"),
            "f1_mean": summary.get("f1_mean"),
        }
        (channel_dir / "cv_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
        (channel_dir / "cv_summary.json").write_text(json.dumps({"val": summary, "overall": overall}, indent=2), encoding="utf-8")
        channel_rows.append({"channel": channel_name, "axis": CHANNEL_NAMES[channel_idx], "index": channel_idx, **overall})

    channel_rows.sort(key=lambda item: float(item["f1_mean"]), reverse=True)
    (OUTPUT_DIR / "channel_ranking.json").write_text(json.dumps(channel_rows, indent=2), encoding="utf-8")
    lines = ["Channel Analysis", "Exploratory ranking by CV validation F1:"]
    for idx, row in enumerate(channel_rows[:6], start=1):
        lines.append(f"{idx}. {row['axis']}: f1={row['f1_mean']:.4f}, acc={row['accuracy_mean']:.4f}")
    (OUTPUT_DIR / "channel_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
