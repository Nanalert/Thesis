#!/usr/bin/env python3
"""Feature-only handling experiments.

These experiments use supervised CV from scratch because changing the feature
space makes the old pretrained encoder incompatible.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# Archived script; requires the original fold files and optional checkpoints.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.feature_method_tests.scripts.plot_helpers import save_f1_plot, save_history_csv, save_loss_plot
from experiments.feature_method_tests.scripts.shared import (
    NumpyDataset,
    apply_scaler,
    choose_device,
    compute_binary_metrics,
    fit_scaler,
    load_csv12,
    set_seed,
)

# =========================
# CONFIG (edit this section)
# =========================
CV_SPLIT_DIR = (Path(__file__).resolve().parents[3] / "split/cv")
OUTPUT_ROOT_DIR = (Path(__file__).resolve().parents[3] / "handling_1")

SEED = 42
EPOCHS = 200
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 5e-4
THRESHOLD = 0.4
USE_EARLY_STOP = True
EARLY_STOP_PATIENCE = 30
DEVICE = "auto"
SCALER_METHOD = "zscore"

FEATURE_METHODS = [
    "enhanced_time_features",
    "frequency_features",
    "hybrid_features",
]
# =========================


class FeatureMLP(nn.Module):
    """Small classifier for handcrafted features."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def basic_time_features(signal: np.ndarray) -> np.ndarray:
    """Current baseline-style time-domain stats."""
    x = signal.astype(np.float32, copy=True)
    x = x - x.mean(axis=0, keepdims=True)

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    min_value = x.min(axis=0)
    max_value = x.max(axis=0)
    rms = np.sqrt((x * x).mean(axis=0))
    abs_mean = np.abs(x).mean(axis=0)
    abs_max = np.abs(x).max(axis=0)
    ptp = max_value - min_value
    return np.concatenate([mean, std, min_value, max_value, rms, abs_mean, abs_max, ptp], axis=0)


def enhanced_time_features(signal: np.ndarray) -> np.ndarray:
    """A richer time-domain feature set."""
    x = signal.astype(np.float32, copy=True)
    x = x - x.mean(axis=0, keepdims=True)

    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    min_value = x.min(axis=0)
    max_value = x.max(axis=0)
    rms = np.sqrt((x * x).mean(axis=0))
    abs_mean = np.abs(x).mean(axis=0)
    abs_max = np.abs(x).max(axis=0)
    ptp = max_value - min_value
    median = np.median(x, axis=0)
    q25 = np.quantile(x, 0.25, axis=0)
    q75 = np.quantile(x, 0.75, axis=0)
    skew = (((x - mean[None, :]) / std[None, :]) ** 3).mean(axis=0)
    kurt = (((x - mean[None, :]) / std[None, :]) ** 4).mean(axis=0)
    zcr = (np.diff(np.signbit(x), axis=0).sum(axis=0) / max(1, x.shape[0] - 1)).astype(np.float32)

    return np.concatenate(
        [mean, std, min_value, max_value, rms, abs_mean, abs_max, ptp, median, q25, q75, skew, kurt, zcr],
        axis=0,
    ).astype(np.float32)


def frequency_features(signal: np.ndarray) -> np.ndarray:
    """Frequency-domain stats from FFT magnitude."""
    x = signal.astype(np.float32, copy=True)
    x = x - x.mean(axis=0, keepdims=True)

    spectrum = np.abs(np.fft.rfft(x, axis=0)).astype(np.float32)
    freq_idx = np.arange(spectrum.shape[0], dtype=np.float32)[:, None]
    power = spectrum ** 2
    total_power = power.sum(axis=0) + 1e-6
    centroid = ((freq_idx * power).sum(axis=0) / total_power).astype(np.float32)
    dominant_bin = np.argmax(power, axis=0).astype(np.float32)
    dominant_bin_norm = dominant_bin / max(1, spectrum.shape[0] - 1)
    dominant_mag = spectrum.max(axis=0)
    total_energy = total_power

    one_third = max(1, spectrum.shape[0] // 3)
    low_ratio = power[:one_third].sum(axis=0) / total_power
    mid_ratio = power[one_third : 2 * one_third].sum(axis=0) / total_power
    high_ratio = power[2 * one_third :].sum(axis=0) / total_power

    prob = power / total_power[None, :]
    entropy = -(prob * np.log(prob + 1e-8)).sum(axis=0)

    return np.concatenate(
        [centroid, dominant_bin_norm, dominant_mag, total_energy, low_ratio, mid_ratio, high_ratio, entropy],
        axis=0,
    ).astype(np.float32)


def hybrid_features(signal: np.ndarray) -> np.ndarray:
    """Combine time and frequency information."""
    return np.concatenate([basic_time_features(signal), frequency_features(signal)], axis=0).astype(np.float32)


def extract_features(signal: np.ndarray, method: str) -> np.ndarray:
    if method == "enhanced_time_features":
        return enhanced_time_features(signal)
    if method == "frequency_features":
        return frequency_features(signal)
    if method == "hybrid_features":
        return hybrid_features(signal)
    raise ValueError(f"Unsupported feature method: {method}")


def load_split(split_dir: Path, split_name: str, method: str) -> tuple[np.ndarray, np.ndarray]:
    x_list = []
    y_list = []

    for label in (0, 1):
        label_dir = split_dir / split_name / f"label_{label}"
        if not label_dir.exists():
            continue
        for csv_path in sorted(label_dir.glob("*.csv")):
            signal = load_csv12(csv_path)
            x_list.append(extract_features(signal, method))
            y_list.append(float(label))

    if not x_list:
        raise RuntimeError(f"No files found for {split_name} in {split_dir}")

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
    if not metric_list:
        return summary
    for key in metric_list[0].keys():
        values = [float(item[key]) for item in metric_list]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary


def make_overall_summary(test_summary: dict[str, float]) -> dict[str, float]:
    return {
        "accuracy_mean": test_summary.get("accuracy_mean"),
        "accuracy_std": test_summary.get("accuracy_std"),
        "precision_mean": test_summary.get("precision_mean"),
        "precision_std": test_summary.get("precision_std"),
        "recall_mean": test_summary.get("recall_mean"),
        "recall_std": test_summary.get("recall_std"),
        "f1_mean": test_summary.get("f1_mean"),
        "f1_std": test_summary.get("f1_std"),
    }


def train_one_fold(method: str, fold_dir: Path, run_dir: Path, device: torch.device) -> dict[str, dict[str, float]]:
    train_x_raw, train_y = load_split(fold_dir, "train", method)
    val_x_raw, val_y = load_split(fold_dir, "val", method)
    test_x_raw, test_y = load_split(fold_dir, "test", method)

    scaler = fit_scaler(train_x_raw, method=SCALER_METHOD)
    train_x = apply_scaler(train_x_raw, scaler)
    val_x = apply_scaler(val_x_raw, scaler)
    test_x = apply_scaler(test_x_raw, scaler)

    model = FeatureMLP(train_x.shape[1]).to(device)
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
        val_probs = predict_probs(model, val_x, BATCH_SIZE, device)
        val_metrics = compute_binary_metrics(val_y, val_probs, threshold=THRESHOLD)

        history.append(
            {"epoch": float(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss), "val_f1": float(val_metrics["f1"])}
        )

        improved = (val_metrics["f1"] > best_f1) or (val_metrics["f1"] == best_f1 and val_loss < best_val_loss)
        if improved:
            best_f1 = float(val_metrics["f1"])
            best_val_loss = float(val_loss)
            patience = 0
            torch.save({"model_state_dict": model.state_dict()}, best_model_path)
        else:
            patience += 1

        print(f"{method} {fold_dir.name} epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f}")
        if USE_EARLY_STOP and patience >= EARLY_STOP_PATIENCE:
            print(f"{method} {fold_dir.name} early stop at epoch {epoch}")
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
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "feature_method": method,
                "fold_name": fold_dir.name,
                "seed": SEED,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "threshold": THRESHOLD,
                "scaler_method": SCALER_METHOD,
                "device": str(device),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return metrics


def run_one_method(method: str, device: torch.device) -> Path:
    method_dir = OUTPUT_ROOT_DIR / method
    method_dir.mkdir(parents=True, exist_ok=True)
    run_dir = method_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{method}"
    run_dir.mkdir(parents=True, exist_ok=False)

    fold_dirs = sorted(path for path in CV_SPLIT_DIR.glob("fold_*") if path.is_dir())
    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    grouped_metrics = {"train": [], "val": [], "test": []}

    for fold_dir in fold_dirs:
        fold_run_dir = run_dir / fold_dir.name
        fold_run_dir.mkdir(parents=True, exist_ok=False)
        fold_metrics = train_one_fold(method, fold_dir, fold_run_dir, device)
        all_metrics[fold_dir.name] = fold_metrics
        for split_name in ("train", "val", "test"):
            grouped_metrics[split_name].append(fold_metrics[split_name])

    summary = {
        "overall": make_overall_summary(summarize_metrics(grouped_metrics["test"])),
        "train": summarize_metrics(grouped_metrics["train"]),
        "val": summarize_metrics(grouped_metrics["val"]),
        "test": summarize_metrics(grouped_metrics["test"]),
    }

    (run_dir / "cv_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    (run_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir


def write_report(result_dirs: list[Path]) -> None:
    rows = []
    for run_dir in result_dirs:
        overall = json.loads((run_dir / "cv_summary.json").read_text(encoding="utf-8"))["overall"]
        rows.append((run_dir.parent.name, overall))
    rows.sort(key=lambda item: float(item[1]["f1_mean"]), reverse=True)

    lines = ["Handling 1 Report", "", "Ranking by CV test F1:"]
    for idx, (name, overall) in enumerate(rows, start=1):
        lines.append(
            f"{idx}. {name}: f1={overall['f1_mean']:.4f}, acc={overall['accuracy_mean']:.4f}, "
            f"prec={overall['precision_mean']:.4f}, recall={overall['recall_mean']:.4f}"
        )
    if rows:
        lines.extend(["", f"Best: {rows[0][0]}", "These runs used feature changes only, one method at a time."])
    (OUTPUT_ROOT_DIR / "handling_1_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    set_seed(SEED)
    device = choose_device(DEVICE)
    result_dirs = []
    for method in FEATURE_METHODS:
        print(f"=== Running feature method: {method} ===")
        result_dirs.append(run_one_method(method, device))
    write_report(result_dirs)
    print(f"Saved handling_1 results in: {OUTPUT_ROOT_DIR}")


if __name__ == "__main__":
    main()
