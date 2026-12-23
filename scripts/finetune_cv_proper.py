#!/usr/bin/env python3
"""Proper fold-to-fold fine-tuning for cross-validation.

This version is intentionally simple:
- one pretrain fold is used with the same fine-tune fold
- all folds are evaluated
- final result is the average of all test folds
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

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT = Path(__file__).resolve().parents[1]

from scripts.models import FineTuneClassifier, PretrainAutoencoder
from scripts.plot_helpers import save_f1_plot, save_history_csv, save_loss_plot
from scripts.shared import (
    NumpyDataset,
    apply_scaler,
    choose_device,
    compute_binary_metrics,
    extract_file_features,
    load_csv12,
    set_seed,
)

# =========================
# CONFIG (edit this section)
# =========================
# Cross-validation split folder.
CV_SPLIT_DIR = PROJECT / "split/cv"

# Pretrain run folder that already contains:
# fold_01/autoencoder.pt
# fold_02/autoencoder.pt
# fold_03/autoencoder.pt
# fold_04/autoencoder.pt
PRETRAIN_CV_RUN_DIR = PROJECT / "old_test/training_runs/pretrain_4folds/20260316_193717_ae_pretrain_basic"

# Where this fine-tune run will be saved.
OUTPUT_ROOT_DIR = PROJECT / "training_runs/finetune_cv_proper"

RUN_NAME = "finetune_proper_cv"
SEED = 42
EPOCHS = 200
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 5e-4
THRESHOLD = 0.4
USE_EARLY_STOP = True
EARLY_STOP_PATIENCE = 30
DEVICE = "auto"  # "auto", "cpu", "cuda"
# =========================


def load_labeled_split(split_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one labeled split and convert each file into one feature vector."""
    x_list = []
    y_list = []

    for label in (0, 1):
        label_dir = split_dir / split_name / f"label_{label}"
        if not label_dir.exists():
            continue

        for csv_path in sorted(label_dir.glob("*.csv")):
            signal = load_csv12(csv_path)
            features = extract_file_features(signal, demean=True)
            x_list.append(features)
            y_list.append(float(label))

    if not x_list:
        raise RuntimeError(f"No labeled files found for split '{split_name}' in {split_dir}")

    x = np.stack(x_list, axis=0).astype(np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    return x, y


def load_scaler(checkpoint: dict[str, object]) -> dict[str, object]:
    """Read saved scaler settings from pretrain checkpoint."""
    if "scaler" not in checkpoint:
        raise RuntimeError("Checkpoint does not contain scaler info.")

    raw_scaler = checkpoint["scaler"]
    scaler = {"method": str(raw_scaler["method"])}
    for key, value in raw_scaler.items():
        if key == "method":
            continue
        scaler[key] = np.asarray(value, dtype=np.float32)
    return scaler


@torch.no_grad()
def predict_probs(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    """Run model on numpy features and return probabilities."""
    model.eval()
    outputs = []

    for start in range(0, x.shape[0], batch_size):
        xb = torch.from_numpy(x[start : start + batch_size]).to(device)
        probs = torch.sigmoid(model(xb)).cpu().numpy()
        outputs.append(probs)

    if outputs:
        return np.concatenate(outputs, axis=0)
    return np.empty((0,), dtype=np.float32)


def eval_loss(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device) -> float:
    """Validation loss without gradient updates."""
    model.eval()
    total_loss = 0.0
    total_items = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            loss = loss_fn(model(xb), yb)
            batch_size = xb.size(0)
            total_loss += float(loss.item()) * batch_size
            total_items += batch_size

    return total_loss / max(1, total_items)


def train_one_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimizer, device: torch.device) -> float:
    """Single training epoch."""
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

        batch_size = xb.size(0)
        total_loss += float(loss.item()) * batch_size
        total_items += batch_size

    return total_loss / max(1, total_items)


def summarize_metrics(metric_list: list[dict[str, float]]) -> dict[str, float]:
    """Average metrics over all folds."""
    if not metric_list:
        return {}

    summary = {}
    for key in metric_list[0].keys():
        values = [float(item[key]) for item in metric_list]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary


def make_overall_summary(test_summary: dict[str, float]) -> dict[str, float]:
    """Keep the same compact overall block used in older CV runs."""
    if not test_summary:
        return {}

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


def train_one_fold(fold_name: str, split_dir: Path, checkpoint_path: Path, run_dir: Path, device: torch.device) -> dict[str, dict[str, float]]:
    """Fine-tune one fold using the matching pretrained fold checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    input_dim = int(checkpoint["input_dim"])
    latent_dim = int(checkpoint["latent_dim"])
    scaler = load_scaler(checkpoint)

    autoencoder = PretrainAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    autoencoder.load_state_dict(checkpoint["model_state_dict"])

    model = FineTuneClassifier(autoencoder.encoder, latent_dim).to(device)

    # Load train/val/test from this exact fold.
    train_x_raw, train_y = load_labeled_split(split_dir, "train")
    val_x_raw, val_y = load_labeled_split(split_dir, "val")
    test_x_raw, test_y = load_labeled_split(split_dir, "test")

    train_x = apply_scaler(train_x_raw, scaler)
    val_x = apply_scaler(val_x_raw, scaler)
    test_x = apply_scaler(test_x_raw, scaler)

    train_ds = NumpyDataset(train_x, train_y)
    val_ds = NumpyDataset(val_x, val_y)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    positive_count = float(train_y.sum())
    negative_count = float(len(train_y) - positive_count)
    if positive_count <= 0:
        raise RuntimeError(f"No positive labeled samples in train split for {fold_name}")

    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negative_count / max(1.0, positive_count)], device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_val_loss = math.inf
    patience = 0
    best_model_path = run_dir / "best_model.pt"

    # Standard train loop with early stop on validation F1.
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = eval_loss(model, val_loader, loss_fn, device)
        val_probs = predict_probs(model, val_x, BATCH_SIZE, device)
        val_metrics = compute_binary_metrics(val_y, val_probs, threshold=THRESHOLD)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_f1": float(val_metrics["f1"]),
            }
        )

        improved = (val_metrics["f1"] > best_f1) or (
            val_metrics["f1"] == best_f1 and val_loss < best_val_loss
        )

        if improved:
            best_f1 = float(val_metrics["f1"])
            best_val_loss = float(val_loss)
            patience = 0
            torch.save({"model_state_dict": model.state_dict()}, best_model_path)
        else:
            patience += 1

        print(
            f"{fold_name} epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f}"
        )

        if USE_EARLY_STOP and patience >= EARLY_STOP_PATIENCE:
            print(f"{fold_name} early stop at epoch {epoch}")
            break

    best_state = torch.load(best_model_path, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])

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
                "fold_name": fold_name,
                "seed": SEED,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "use_early_stop": USE_EARLY_STOP,
                "early_stop_patience": EARLY_STOP_PATIENCE,
                "threshold": THRESHOLD,
                "device": str(device),
                "pretrain_ckpt": str(checkpoint_path),
                "fold_input_dir": str(split_dir),
                "scaler_method_used": str(scaler["method"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return metrics


def main() -> None:
    # 1) Setup
    set_seed(SEED)
    device = choose_device(DEVICE)

    fold_dirs = sorted(path for path in CV_SPLIT_DIR.glob("fold_*") if path.is_dir())
    if not fold_dirs:
        raise RuntimeError(f"No fold directories found in {CV_SPLIT_DIR}")

    run_dir = OUTPUT_ROOT_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{RUN_NAME}"
    run_dir.mkdir(parents=True, exist_ok=False)

    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    grouped_metrics = {"train": [], "val": [], "test": []}

    # 2) Run all folds with matching checkpoints.
    for fold_dir in fold_dirs:
        fold_name = fold_dir.name
        checkpoint_path = PRETRAIN_CV_RUN_DIR / fold_name / "autoencoder.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing matching pretrained checkpoint for {fold_name}: {checkpoint_path}"
            )

        fold_run_dir = run_dir / fold_name
        fold_run_dir.mkdir(parents=True, exist_ok=False)

        fold_metrics = train_one_fold(
            fold_name=fold_name,
            split_dir=fold_dir,
            checkpoint_path=checkpoint_path,
            run_dir=fold_run_dir,
            device=device,
        )
        all_metrics[fold_name] = fold_metrics

        for split_name in ("train", "val", "test"):
            grouped_metrics[split_name].append(fold_metrics[split_name])

    # 3) Save average results across folds.
    train_summary = summarize_metrics(grouped_metrics["train"])
    val_summary = summarize_metrics(grouped_metrics["val"])
    test_summary = summarize_metrics(grouped_metrics["test"])
    summary = {
        "overall": make_overall_summary(test_summary),
        "train": train_summary,
        "val": val_summary,
        "test": test_summary,
    }

    (run_dir / "cv_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    (run_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "use_early_stop": USE_EARLY_STOP,
                "early_stop_patience": EARLY_STOP_PATIENCE,
                "use_cross_validation": True,
                "threshold": THRESHOLD,
                "device": str(device),
                # Keep the same naming style as older CV runs.
                "cv_root_dir": str(CV_SPLIT_DIR),
                # In proper CV each fold uses its own checkpoint, so we save the root
                # folder plus the exact checkpoint used for each fold.
                "pretrain_ckpt_root": str(PRETRAIN_CV_RUN_DIR),
                "matching_fold_checkpoints": {
                    fold_dir.name: str(PRETRAIN_CV_RUN_DIR / fold_dir.name / "autoencoder.pt")
                    for fold_dir in fold_dirs
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Saved proper CV fine-tune run to: {run_dir}")


if __name__ == "__main__":
    main()
