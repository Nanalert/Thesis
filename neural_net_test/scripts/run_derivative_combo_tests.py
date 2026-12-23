#!/usr/bin/env python3
"""Derivative-combo experiment.

Goal:
- Keep the same split, seeds, metrics, and saving style.
- Test derivative with channel count, ablation, attention, multi-view, and sliding window.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.signal_pipeline import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, FIXED_LENGTH, PEAK_WINDOW_ROWS,
    aggregate_file_probs, make_loader, normalize, predict_probs, resize_signal, train_model,
    load_stack, transform_signal as transform_peak,
)
from neural_net_test.scripts.common_nn import (
    SENSOR_1,
    SENSOR_2,
    SENSOR_3,
    DEVICE,
    RANKED_CHANNELS,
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
EXPERIMENT_NAME = "25_derivative_combo_tests"
FOLDS = [1, 2, 3, 4]
SLIDE_WINDOW_ROWS = 1000
SLIDE_STRIDE_ROWS = 500
# =========================

TOP4 = TOP4_CHANNELS
TOP6 = RANKED_CHANNELS[:6]
TOP8 = RANKED_CHANNELS[:8]
ALL12 = list(range(12))

TESTS = [
    {"name": "derivative_peak_top4_inception", "group": "baseline", "kind": "derivative", "model": "inception", "channels": TOP4},
    {"name": "derivative_peak_top4_remove_sensor3", "group": "remove_sensor3", "kind": "derivative", "model": "inception", "channels": [c for c in TOP4 if c not in SENSOR_3]},
    {"name": "derivative_peak_top6_inception", "group": "channel_count", "kind": "derivative", "model": "inception", "channels": TOP6},
    {"name": "derivative_peak_top8_inception", "group": "channel_count", "kind": "derivative", "model": "inception", "channels": TOP8},
    {"name": "derivative_peak_all12_inception", "group": "channel_count", "kind": "derivative", "model": "inception", "channels": ALL12},
    {"name": "multiview_raw_derivative_top4", "group": "multiview", "kind": "raw_derivative", "model": "inception", "channels": TOP4},
    {"name": "multiview_raw_derivative_energy_top4", "group": "multiview", "kind": "raw_derivative_energy", "model": "inception", "channels": TOP4},
    {"name": "derivative_peak_top4_attention", "group": "attention", "kind": "derivative", "model": "attention", "channels": TOP4},
    {"name": "derivative_ablation_all12_inception", "group": "ablation", "kind": "derivative", "model": "inception", "channels": ALL12},
    {"name": "derivative_ablation_remove_sensor1", "group": "ablation", "kind": "derivative", "model": "inception", "channels": SENSOR_2 + SENSOR_3},
    {"name": "derivative_ablation_remove_sensor2", "group": "ablation", "kind": "derivative", "model": "inception", "channels": SENSOR_1 + SENSOR_3},
    {"name": "derivative_ablation_remove_sensor3", "group": "ablation", "kind": "derivative", "model": "inception", "channels": SENSOR_1 + SENSOR_2},
    {"name": "derivative_sliding_top4_inception", "group": "sliding", "kind": "sliding_derivative", "model": "inception", "channels": TOP4},
]

SLIDING_CACHE: dict[tuple[str, int], tuple] = {}


def make_windows(x: np.ndarray, channels: list[int]) -> np.ndarray:
    windows = []
    if x.shape[0] <= SLIDE_WINDOW_ROWS:
        chunks = [x]
    else:
        starts = list(range(0, x.shape[0] - SLIDE_WINDOW_ROWS + 1, SLIDE_STRIDE_ROWS))
        last = x.shape[0] - SLIDE_WINDOW_ROWS
        if starts[-1] != last:
            starts.append(last)
        chunks = [x[s:s + SLIDE_WINDOW_ROWS] for s in starts]
    for chunk in chunks:
        z = resize_signal(chunk, FIXED_LENGTH)[:, channels]
        dz = np.diff(z, axis=0, prepend=z[:1]).astype(np.float32)
        windows.append(dz.T)
    return np.stack(windows).astype(np.float32)


def load_window_stack(paths: list[Path], labels: np.ndarray, channels: list[int]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    xs, ys, ids = [], [], []
    for file_id, (p, y) in enumerate(zip(paths, labels)):
        wx = make_windows(load_csv12(p), channels)
        xs.append(wx)
        ys.extend([float(y)] * len(wx))
        ids.extend([file_id] * len(wx))
    return np.concatenate(xs, axis=0).astype(np.float32), np.asarray(ys, dtype=np.float32), ids


def make_model(model_name: str, channels: int) -> nn.Module:
    if model_name == "inception":
        return InceptionNet1D(channels, "gelu").to(DEVICE)
    if model_name == "attention":
        return AttentionCNN1D(channels, "gelu").to(DEVICE)
    raise ValueError(model_name)


def save_run(out_dir: Path, cfg: dict[str, object], fold: int, run_name: str, seed: int, scaler: dict[str, object], train_paths: list[Path], val_paths: list[Path], test_paths: list[Path], metrics: dict[str, object]) -> None:
    save_json(out_dir / "config.json", {
        "experiment": cfg.get("experiment", EXPERIMENT_NAME),
        "peak_window_rows": PEAK_WINDOW_ROWS,
        "fixed_length": FIXED_LENGTH,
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


def run_regular(cfg: dict[str, object], fold: int, run_name: str, seed: int, out_dir: Path, *, splits=None) -> dict[str, object]:
    if splits is None:
        splits = {part: list_labeled(fold, part) for part in ("train", "val", "test")}
    train_paths, y_train = splits["train"]
    val_paths, y_val = splits["val"]
    test_paths, y_test = splits["test"]
    channels = list(cfg["channels"])
    train_x = load_stack(train_paths, channels, str(cfg["kind"]))
    val_x = load_stack(val_paths, channels, str(cfg["kind"]))
    test_x = load_stack(test_paths, channels, str(cfg["kind"]))
    train_x, val_x, test_x, scaler = normalize(train_x, val_x, test_x)
    model = make_model(str(cfg["model"]), train_x.shape[1])
    best_val, best_epoch = train_model(model, make_loader(train_x, y_train, True), make_loader(val_x, y_val, False), out_dir)
    model = make_model(str(cfg["model"]), train_x.shape[1])
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    val_prob = predict_probs(model, val_x, y_val)
    test_prob = predict_probs(model, test_x, y_test)
    metrics = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        **threshold_metrics(y_val, val_prob, y_test, test_prob),
    }
    save_json(out_dir / "predictions.json", {
        part: [{"file": p.name, "label": int(y), "probability": float(prob)}
               for p, y, prob in zip(paths, labels, probs)]
        for part, paths, labels, probs in (
            ("val", val_paths, y_val, val_prob), ("test", test_paths, y_test, test_prob)
        )
    })
    save_run(out_dir, cfg, fold, run_name, seed, scaler, train_paths, val_paths, test_paths, metrics)
    return metrics


def run_sliding(cfg: dict[str, object], fold: int, run_name: str, seed: int, out_dir: Path) -> dict[str, object]:
    cache_key = (str(cfg["name"]), fold)
    if cache_key not in SLIDING_CACHE:
        train_paths, y_train_file = list_labeled(fold, "train")
        val_paths, y_val_file = list_labeled(fold, "val")
        test_paths, y_test_file = list_labeled(fold, "test")
        channels = list(cfg["channels"])
        train_x, y_train_win, train_ids = load_window_stack(train_paths, y_train_file, channels)
        val_x, y_val_win, val_ids = load_window_stack(val_paths, y_val_file, channels)
        test_x, y_test_win, test_ids = load_window_stack(test_paths, y_test_file, channels)
        SLIDING_CACHE[cache_key] = (train_x, y_train_win, train_ids, val_x, y_val_win, val_ids, test_x, y_test_win, test_ids, train_paths, val_paths, test_paths)
    train_x, y_train_win, train_ids, val_x, y_val_win, val_ids, test_x, y_test_win, test_ids, train_paths, val_paths, test_paths = SLIDING_CACHE[cache_key]
    y_val_file = np.asarray([float(y_val_win[np.asarray(val_ids) == i][0]) for i in range(len(val_paths))], dtype=np.float32)
    y_test_file = np.asarray([float(y_test_win[np.asarray(test_ids) == i][0]) for i in range(len(test_paths))], dtype=np.float32)
    train_x, val_x, test_x, scaler = normalize(train_x, val_x, test_x)
    model = make_model("inception", train_x.shape[1])
    best_val, best_epoch = train_model(model, make_loader(train_x, y_train_win, True), make_loader(val_x, y_val_win, False), out_dir)
    model = make_model("inception", train_x.shape[1])
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    val_prob_win = predict_probs(model, val_x, y_val_win)
    test_prob_win = predict_probs(model, test_x, y_test_win)
    val_prob_file = aggregate_file_probs(val_prob_win, val_ids, len(val_paths))
    test_prob_file = aggregate_file_probs(test_prob_win, test_ids, len(test_paths))
    metrics = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        **threshold_metrics(y_val_file, val_prob_file, y_test_file, test_prob_file),
        "val_window_level_fixed_0_5": binary_metrics(y_val_win, val_prob_win, 0.5),
        "test_window_level_fixed_0_5": binary_metrics(y_test_win, test_prob_win, 0.5),
    }
    save_run(out_dir, cfg, fold, run_name, seed, scaler, train_paths, val_paths, test_paths, metrics)
    return metrics


def load_rows(path: Path) -> list[dict[str, object]]:
    return json.loads(path.read_text()) if path.exists() else []


def main() -> None:
    out_root = OUT_ROOT / EXPERIMENT_NAME
    summary_path = out_root / "summary.json"
    rows = load_rows(summary_path)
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
                if cfg["kind"] == "sliding_derivative":
                    metrics = run_sliding(cfg, fold, run_name, seed, out_dir)
                else:
                    metrics = run_regular(cfg, fold, run_name, seed, out_dir)
                tm = metrics["test_tuned_threshold"]
                row = {
                    "test": cfg["name"],
                    "group": cfg["group"],
                    "kind": cfg["kind"],
                    "model": cfg["model"],
                    "channels": list(cfg["channels"]),
                    "n_channels": len(cfg["channels"]),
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
