#!/usr/bin/env python3
"""Experiment 6: neural-network data handling tests.

Only the data handling changes. The classifier stays as feature-based MLP.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    SENSOR_1,
    SENSOR_2,
    SENSOR_3,
    resize_signal,
    DEVICE,
    RANKED_CHANNELS,
    OUT_ROOT,
    SEED_RUNS,
    append_epoch,
    basic_features,
    binary_metrics,
    list_labeled,
    load_csv12,
    loader,
    save_json,
    set_seed,
    tune_threshold,
    threshold_metrics,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
FOLDS = [1, 2, 3, 4]
FIXED_LENGTH = 512
LABELED_OUTLIER = "25.08.17-22.csv"
TOP4 = RANKED_CHANNELS[:4]
TOP6 = RANKED_CHANNELS[:6]
ALL12 = list(range(12))
# =========================

STRATEGIES = [
    {"name": "baseline_top4", "channels": TOP4, "crop": "full", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "drop_labeled_outlier_top4", "channels": TOP4, "crop": "full", "norm": "train_zscore", "balance": "none", "drop_outlier": True},
    {"name": "top6_channels", "channels": TOP6, "crop": "full", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "all12_channels", "channels": ALL12, "crop": "full", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "sensor1_only", "channels": SENSOR_1, "crop": "full", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "sensor2_only", "channels": SENSOR_2, "crop": "full", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "sensor3_only", "channels": SENSOR_3, "crop": "full", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "early_window_rows_0_1000", "channels": TOP4, "crop": "rows_0_1000", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "peak_centered_window", "channels": TOP4, "crop": "peak_centered", "norm": "train_zscore", "balance": "none", "drop_outlier": False},
    {"name": "per_file_zscore_top4", "channels": TOP4, "crop": "full", "norm": "per_file_zscore", "balance": "none", "drop_outlier": False},
    {"name": "per_file_maxabs_top4", "channels": TOP4, "crop": "full", "norm": "per_file_maxabs", "balance": "none", "drop_outlier": False},
    {"name": "class_balanced_sampler_top4", "channels": TOP4, "crop": "full", "norm": "train_zscore", "balance": "sampler", "drop_outlier": False},
    {"name": "class_weighted_loss_top4", "channels": TOP4, "crop": "full", "norm": "train_zscore", "balance": "weighted_loss", "drop_outlier": False},
]

LEAVE_FOLDER_OUT_GROUPS = ["25.08.10", "25.08.17", "25.08.26"]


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


def crop_signal(x: np.ndarray, crop: str, channels: list[int]) -> np.ndarray:
    if crop == "full":
        y = x
    elif crop == "rows_0_1000":
        y = x[:1000]
    elif crop == "peak_centered":
        # Use selected channels to locate strongest event, then crop around it.
        score = np.abs(x[:, channels]).mean(axis=1)
        center = int(np.argmax(score))
        half = 500
        start = max(0, center - half)
        end = min(x.shape[0], start + 1000)
        start = max(0, end - 1000)
        y = x[start:end]
    else:
        raise ValueError(crop)
    return resize_signal(y)


def load_stack(paths: list[Path], channels: list[int], crop: str) -> np.ndarray:
    xs = []
    for p in paths:
        x = crop_signal(load_csv12(p), crop, channels)
        xs.append(x[:, channels].T)
    return np.stack(xs).astype(np.float32)


def normalize_data(train: np.ndarray, val: np.ndarray, test: np.ndarray, method: str):
    if method == "train_zscore":
        mean = train.mean(axis=(0, 2), keepdims=True)
        std = np.where(train.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, train.std(axis=(0, 2), keepdims=True))
        scaler = {"method": method, "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}
        return ((train - mean) / std).astype(np.float32), ((val - mean) / std).astype(np.float32), ((test - mean) / std).astype(np.float32), scaler
    if method == "per_file_zscore":
        def f(x):
            mean = x.mean(axis=2, keepdims=True)
            std = np.where(x.std(axis=2, keepdims=True) < 1e-6, 1e-6, x.std(axis=2, keepdims=True))
            return ((x - mean) / std).astype(np.float32)
        return f(train), f(val), f(test), {"method": method}
    if method == "per_file_maxabs":
        def f(x):
            scale = np.where(np.abs(x).max(axis=2, keepdims=True) < 1e-6, 1e-6, np.abs(x).max(axis=2, keepdims=True))
            return (x / scale).astype(np.float32)
        return f(train), f(val), f(test), {"method": method}
    raise ValueError(method)


def features_and_scale(train_raw: np.ndarray, val_raw: np.ndarray, test_raw: np.ndarray):
    x_train = basic_features(train_raw)
    x_val = basic_features(val_raw)
    x_test = basic_features(test_raw)
    mean = x_train.mean(axis=0, keepdims=True)
    std = np.where(x_train.std(axis=0, keepdims=True) < 1e-6, 1e-6, x_train.std(axis=0, keepdims=True))
    return ((x_train - mean) / std).astype(np.float32), ((x_val - mean) / std).astype(np.float32), ((x_test - mean) / std).astype(np.float32)


def make_loader(x: np.ndarray, y: np.ndarray, balance: str, shuffle: bool = True):
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    if balance == "sampler" and shuffle:
        counts = np.bincount(y.astype(int), minlength=2)
        weights = np.asarray([1.0 / max(1, counts[int(v)]) for v in y], dtype=np.float32)
        sampler = WeightedRandomSampler(torch.tensor(weights), num_samples=len(weights), replacement=True)
        return DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def train_model(model, train_loader, val_loader, out_dir: Path, pos_weight: float | None = None):
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    if pos_weight is None:
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=DEVICE))
    best_val = float("inf")
    best_epoch = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))
        model.eval()
        val_losses = []
        val_probs, val_true = [], []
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
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "model.pt")
    return best_val, best_epoch


def predict(model, x: np.ndarray):
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in make_loader(x, np.zeros(len(x), dtype=np.float32), "none", False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def run_cv_strategy(strategy: dict[str, object]) -> list[dict[str, object]]:
    rows = []
    for fold in FOLDS:
        train_paths, y_train = list_labeled(fold, "train")
        val_paths, y_val = list_labeled(fold, "val")
        test_paths, y_test = list_labeled(fold, "test")
        if strategy["drop_outlier"]:
            train_keep = [i for i, p in enumerate(train_paths) if p.name != LABELED_OUTLIER]
            val_keep = [i for i, p in enumerate(val_paths) if p.name != LABELED_OUTLIER]
            test_keep = [i for i, p in enumerate(test_paths) if p.name != LABELED_OUTLIER]
            train_paths, y_train = [train_paths[i] for i in train_keep], y_train[train_keep]
            val_paths, y_val = [val_paths[i] for i in val_keep], y_val[val_keep]
            test_paths, y_test = [test_paths[i] for i in test_keep], y_test[test_keep]

        train_raw = load_stack(train_paths, strategy["channels"], strategy["crop"])
        val_raw = load_stack(val_paths, strategy["channels"], strategy["crop"])
        test_raw = load_stack(test_paths, strategy["channels"], strategy["crop"])
        train_raw, val_raw, test_raw, scaler = normalize_data(train_raw, val_raw, test_raw, strategy["norm"])
        x_train, x_val, x_test = features_and_scale(train_raw, val_raw, test_raw)

        for run_name, seed in SEED_RUNS:
            set_seed(seed)
            out_dir = OUT_ROOT / "06_data_handling_binary" / strategy["name"] / f"fold_{fold:02d}" / run_name
            out_dir.mkdir(parents=True, exist_ok=True)
            save_json(out_dir / "config.json", {
                "experiment": "data_handling_binary",
                "strategy": strategy,
                "fold": fold,
                "seed": seed,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "normalization": scaler,
                "train_files": [p.name for p in train_paths],
                "val_files": [p.name for p in val_paths],
                "test_files": [p.name for p in test_paths],
            })
            pos_weight = None
            if strategy["balance"] == "weighted_loss":
                counts = np.bincount(y_train.astype(int), minlength=2)
                pos_weight = float(counts[0] / max(1, counts[1]))
            model = MLP(x_train.shape[1]).to(DEVICE)
            best_val, best_epoch = train_model(
                model,
                make_loader(x_train, y_train, strategy["balance"]),
                make_loader(x_val, y_val, "none", False),
                out_dir,
                pos_weight,
            )
            model = MLP(x_train.shape[1]).to(DEVICE)
            model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
            val_prob = predict(model, x_val)
            test_prob = predict(model, x_test)
            metrics = {
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
                **threshold_metrics(y_val, val_prob, y_test, test_prob),
            }
            save_json(out_dir / "metrics.json", metrics)
            rows.append({
                "strategy": strategy["name"],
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
    return rows


def collect_unique_labeled() -> tuple[list[Path], np.ndarray]:
    seen = {}
    for split in ["train", "val", "test"]:
        paths, labels = list_labeled(1, split)
        for p, y in zip(paths, labels):
            seen[p.name] = (p, int(y))
    items = [seen[k] for k in sorted(seen)]
    return [p for p, _ in items], np.asarray([y for _, y in items], dtype=np.float32)


def group_name(path: Path) -> str:
    return "25." + ".".join(path.name.split("-")[0].split(".")[1:])


def run_leave_folder_out() -> list[dict[str, object]]:
    paths, labels = collect_unique_labeled()
    rows = []
    strategy_name = "leave_folder_out_top4"
    for group in LEAVE_FOLDER_OUT_GROUPS:
        test_idx = [i for i, p in enumerate(paths) if p.name.startswith(group)]
        trainval_idx = [i for i, p in enumerate(paths) if not p.name.startswith(group)]
        if len(test_idx) == 0 or len(trainval_idx) < 8:
            continue
        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=0.25,
            random_state=42,
            stratify=labels[trainval_idx],
        )
        train_paths = [paths[i] for i in train_idx]
        val_paths = [paths[i] for i in val_idx]
        test_paths = [paths[i] for i in test_idx]
        y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]
        train_raw = load_stack(train_paths, TOP4, "full")
        val_raw = load_stack(val_paths, TOP4, "full")
        test_raw = load_stack(test_paths, TOP4, "full")
        train_raw, val_raw, test_raw, scaler = normalize_data(train_raw, val_raw, test_raw, "train_zscore")
        x_train, x_val, x_test = features_and_scale(train_raw, val_raw, test_raw)
        for run_name, seed in SEED_RUNS:
            set_seed(seed)
            out_dir = OUT_ROOT / "06_data_handling_binary" / strategy_name / group / run_name
            out_dir.mkdir(parents=True, exist_ok=True)
            save_json(out_dir / "config.json", {
                "experiment": "data_handling_binary",
                "strategy": strategy_name,
                "left_out_group": group,
                "seed": seed,
                "normalization": scaler,
                "train_files": [p.name for p in train_paths],
                "val_files": [p.name for p in val_paths],
                "test_files": [p.name for p in test_paths],
            })
            model = MLP(x_train.shape[1]).to(DEVICE)
            best_val, best_epoch = train_model(model, make_loader(x_train, y_train, "none"), make_loader(x_val, y_val, "none", False), out_dir)
            model = MLP(x_train.shape[1]).to(DEVICE)
            model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
            val_prob = predict(model, x_val)
            test_prob = predict(model, x_test)
            metrics = {
                "best_val_loss": best_val,
                "best_epoch": best_epoch,
                **threshold_metrics(y_val, val_prob, y_test, test_prob),
            }
            save_json(out_dir / "metrics.json", metrics)
            rows.append({
                "strategy": strategy_name,
                "left_out_group": group,
                "run": run_name,
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"],
                "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"],
                "test_roc_auc": metrics["test_tuned_threshold"].get("roc_auc", float("nan")),
                "test_pr_auc": metrics["test_tuned_threshold"].get("pr_auc", float("nan")),
            })
    return rows


def main() -> None:
    rows = []
    for strategy in STRATEGIES:
        rows.extend(run_cv_strategy(strategy))
    rows.extend(run_leave_folder_out())
    save_json(OUT_ROOT / "06_data_handling_binary" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
