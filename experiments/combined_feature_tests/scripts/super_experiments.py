#!/usr/bin/env python3
"""Best-effort experiment batch inside super_test only."""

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

from experiments.combined_feature_tests.scripts.plot_helpers import save_f1_plot, save_history_csv, save_loss_plot
from experiments.combined_feature_tests.scripts.shared import (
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
CV_SPLIT_DIR = (Path(__file__).resolve().parents[3] / "split/cv")
OUTPUT_ROOT_DIR = (Path(__file__).resolve().parents[3] / "super_test")

SEED = 42
EPOCHS = 200
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 5e-4
DEFAULT_THRESHOLD = 0.4
USE_EARLY_STOP = True
EARLY_STOP_PATIENCE = 30
DEVICE = "auto"
SCALER_METHOD = "zscore"

# 1-based channel ids from earlier channel ranking.
TOP4_CHANNELS = [3, 8, 7, 10]
TOP6_CHANNELS = [3, 8, 7, 10, 2, 11]
TOP_OUTLIER = "25.07.30-13.csv"

EXPERIMENTS = [
    {
        "name": "freq_all_fixed_threshold",
        "feature_method": "frequency",
        "channels": None,
        "drop_files": [],
        "tune_threshold": False,
    },
    {
        "name": "freq_all_val_threshold",
        "feature_method": "frequency",
        "channels": None,
        "drop_files": [],
        "tune_threshold": True,
    },
    {
        "name": "freq_top4_fixed_threshold",
        "feature_method": "frequency",
        "channels": TOP4_CHANNELS,
        "drop_files": [],
        "tune_threshold": False,
    },
    {
        "name": "freq_top6_val_threshold",
        "feature_method": "frequency",
        "channels": TOP6_CHANNELS,
        "drop_files": [],
        "tune_threshold": True,
    },
    {
        "name": "hybrid_top6_val_threshold",
        "feature_method": "hybrid",
        "channels": TOP6_CHANNELS,
        "drop_files": [],
        "tune_threshold": True,
    },
    {
        "name": "freq_top6_drop_outlier_val_threshold",
        "feature_method": "frequency",
        "channels": TOP6_CHANNELS,
        "drop_files": [TOP_OUTLIER],
        "tune_threshold": True,
    },
]
# =========================


class FeatureMLP(nn.Module):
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


def select_channels(signal: np.ndarray, channels: list[int] | None) -> np.ndarray:
    if channels is None:
        return signal
    idx = [channel - 1 for channel in channels]
    return signal[:, idx]


def basic_time_features(signal: np.ndarray) -> np.ndarray:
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
    return np.concatenate([mean, std, min_value, max_value, rms, abs_mean, abs_max, ptp], axis=0).astype(np.float32)


def frequency_features(signal: np.ndarray) -> np.ndarray:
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


def extract_features(signal: np.ndarray, feature_method: str) -> np.ndarray:
    if feature_method == "frequency":
        return frequency_features(signal)
    if feature_method == "hybrid":
        return np.concatenate([basic_time_features(signal), frequency_features(signal)], axis=0).astype(np.float32)
    raise ValueError(f"Unsupported feature method: {feature_method}")


def load_split(split_dir: Path, split_name: str, feature_method: str, channels: list[int] | None, drop_files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x_list = []
    y_list = []
    blocked = set(drop_files)
    for label in (0, 1):
        label_dir = split_dir / split_name / f"label_{label}"
        if not label_dir.exists():
            continue
        for csv_path in sorted(label_dir.glob("*.csv")):
            if csv_path.name in blocked:
                continue
            signal = load_csv12(csv_path)
            signal = select_channels(signal, channels)
            x_list.append(extract_features(signal, feature_method))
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


def best_threshold_from_val(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_threshold = DEFAULT_THRESHOLD
    best_f1 = -1.0
    for threshold in np.linspace(0.2, 0.8, 25):
        f1 = compute_binary_metrics(y_true, y_prob, threshold=float(threshold))["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)
    return best_threshold


def summarize_metrics(metric_list: list[dict[str, float]]) -> dict[str, float]:
    summary = {}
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


def train_one_fold(experiment: dict[str, object], fold_dir: Path, run_dir: Path, device: torch.device) -> dict[str, dict[str, float]]:
    train_x_raw, train_y = load_split(fold_dir, "train", str(experiment["feature_method"]), experiment["channels"], experiment["drop_files"])
    val_x_raw, val_y = load_split(fold_dir, "val", str(experiment["feature_method"]), experiment["channels"], experiment["drop_files"])
    test_x_raw, test_y = load_split(fold_dir, "test", str(experiment["feature_method"]), experiment["channels"], experiment["drop_files"])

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

    history = []
    best_f1 = -1.0
    best_val_loss = math.inf
    patience = 0
    best_model_path = run_dir / "best_model.pt"

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = eval_loss(model, val_loader, loss_fn, device)
        val_probs = predict_probs(model, val_x, BATCH_SIZE, device)
        val_metrics = compute_binary_metrics(val_y, val_probs, threshold=DEFAULT_THRESHOLD)
        history.append({"epoch": float(epoch), "train_loss": float(train_loss), "val_loss": float(val_loss), "val_f1": float(val_metrics["f1"])})

        improved = (val_metrics["f1"] > best_f1) or (val_metrics["f1"] == best_f1 and val_loss < best_val_loss)
        if improved:
            best_f1 = float(val_metrics["f1"])
            best_val_loss = float(val_loss)
            patience = 0
            torch.save({"model_state_dict": model.state_dict()}, best_model_path)
        else:
            patience += 1

        print(
            f"{experiment['name']} {fold_dir.name} epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f}"
        )
        if USE_EARLY_STOP and patience >= EARLY_STOP_PATIENCE:
            print(f"{experiment['name']} {fold_dir.name} early stop at epoch {epoch}")
            break

    model.load_state_dict(torch.load(best_model_path, map_location=device)["model_state_dict"])
    val_probs = predict_probs(model, val_x, BATCH_SIZE, device)
    threshold = best_threshold_from_val(val_y, val_probs) if experiment["tune_threshold"] else DEFAULT_THRESHOLD

    metrics = {
        "train": compute_binary_metrics(train_y, predict_probs(model, train_x, BATCH_SIZE, device), threshold=threshold),
        "val": compute_binary_metrics(val_y, val_probs, threshold=threshold),
        "test": compute_binary_metrics(test_y, predict_probs(model, test_x, BATCH_SIZE, device), threshold=threshold),
    }

    save_history_csv(run_dir / "history.csv", history)
    save_loss_plot(run_dir / "loss_curve.png", history)
    save_f1_plot(run_dir / "val_f1_curve.png", history)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps({"experiment": experiment, "used_threshold": threshold}, indent=2), encoding="utf-8")
    return metrics


def run_one_experiment(experiment: dict[str, object], device: torch.device) -> Path:
    exp_dir = OUTPUT_ROOT_DIR / str(experiment["name"])
    exp_dir.mkdir(parents=True, exist_ok=True)
    run_dir = exp_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{experiment['name']}"
    run_dir.mkdir(parents=True, exist_ok=False)

    fold_dirs = sorted(path for path in CV_SPLIT_DIR.glob("fold_*") if path.is_dir())
    all_metrics = {}
    grouped = {"train": [], "val": [], "test": []}

    for fold_dir in fold_dirs:
        fold_run_dir = run_dir / fold_dir.name
        fold_run_dir.mkdir(parents=True, exist_ok=False)
        fold_metrics = train_one_fold(experiment, fold_dir, fold_run_dir, device)
        all_metrics[fold_dir.name] = fold_metrics
        for split_name in ("train", "val", "test"):
            grouped[split_name].append(fold_metrics[split_name])

    summary = {
        "overall": make_overall_summary(summarize_metrics(grouped["test"])),
        "train": summarize_metrics(grouped["train"]),
        "val": summarize_metrics(grouped["val"]),
        "test": summarize_metrics(grouped["test"]),
    }
    (run_dir / "cv_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    (run_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir


def write_report(result_dirs: list[Path]) -> None:
    rows = []
    lines = ["Super Test Report", ""]
    for run_dir in result_dirs:
        config = json.loads((run_dir / "fold_01" / "config.json").read_text(encoding="utf-8"))["experiment"]
        overall = json.loads((run_dir / "cv_summary.json").read_text(encoding="utf-8"))["overall"]
        rows.append((run_dir.parent.name, overall))
        lines.append(f"- tested: {config['name']}")
        lines.append(f"  feature={config['feature_method']}, channels={config['channels']}, drop_files={config['drop_files']}, tune_threshold={config['tune_threshold']}")

    rows.sort(key=lambda item: float(item[1]["f1_mean"]), reverse=True)
    lines.extend(["", "Ranking by CV test F1:"])
    for idx, (name, overall) in enumerate(rows, start=1):
        lines.append(f"- {idx}. {name}: f1={overall['f1_mean']:.4f}, acc={overall['accuracy_mean']:.4f}")
    if rows:
        lines.extend(["", f"- best: {rows[0][0]}"])
    (OUTPUT_ROOT_DIR / "super_test_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    set_seed(SEED)
    device = choose_device(DEVICE)
    result_dirs = []
    for experiment in EXPERIMENTS:
        print(f"=== Running {experiment['name']} ===")
        result_dirs.append(run_one_experiment(experiment, device))
    write_report(result_dirs)
    print(f"Saved super_test results in: {OUTPUT_ROOT_DIR}")


if __name__ == "__main__":
    main()
