#!/usr/bin/env python3
"""Run one fine-tune CV experiment per augmentation method.

This file is isolated under ``test`` so the main training scripts stay unchanged.
Each augmentation is tested on train only. Val/test remain clean.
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

from experiments.augmentation_tests.scripts.models import FineTuneClassifier, PretrainAutoencoder
from experiments.augmentation_tests.scripts.plot_helpers import save_f1_plot, save_history_csv, save_loss_plot
from experiments.augmentation_tests.scripts.shared import (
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
CV_SPLIT_DIR = (Path(__file__).resolve().parents[3] / "split/cv")
PRETRAIN_CV_RUN_DIR = (Path(__file__).resolve().parents[3] / "old_test/training_runs/pretrain_4folds/20260316_193717_ae_pretrain_basic")
TEST_ROOT_DIR = (Path(__file__).resolve().parents[3] / "test")

SEED = 42
EPOCHS = 200
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 5e-4
THRESHOLD = 0.4
USE_EARLY_STOP = True
EARLY_STOP_PATIENCE = 30
DEVICE = "auto"  # "auto", "cpu", "cuda"

# One method per run. No mixed augmentations here.
AUGMENTATIONS = [
    "amplitude_scaling",
    "time_shift",
    "gaussian_noise",
    "channel_masking",
    "time_stretch",
    "mixup_features",
]
# =========================


def load_scaler(checkpoint: dict[str, object]) -> dict[str, object]:
    """Read saved scaler settings from pretrain checkpoint."""
    raw_scaler = checkpoint["scaler"]
    scaler = {"method": str(raw_scaler["method"])}
    for key, value in raw_scaler.items():
        if key == "method":
            continue
        scaler[key] = np.asarray(value, dtype=np.float32)
    return scaler


def shift_signal(signal: np.ndarray, shift: int) -> np.ndarray:
    """Shift left/right and fill empty part with zeros."""
    out = np.zeros_like(signal)
    if shift > 0:
        out[shift:] = signal[:-shift]
    elif shift < 0:
        out[:shift] = signal[-shift:]
    else:
        out[:] = signal
    return out


def stretch_signal(signal: np.ndarray, factor: float) -> np.ndarray:
    """Mild time stretch back to the original length."""
    length = signal.shape[0]
    source_x = np.arange(length, dtype=np.float32)
    warped_x = np.linspace(0, length - 1, num=length, dtype=np.float32) / factor
    warped_x = np.clip(warped_x, 0, length - 1)

    out = np.empty_like(signal)
    for channel in range(signal.shape[1]):
        out[:, channel] = np.interp(warped_x, source_x, signal[:, channel]).astype(np.float32)
    return out


def augment_signal(signal: np.ndarray, method: str, rng: np.random.Generator) -> np.ndarray:
    """Apply one raw-signal augmentation."""
    x = signal.astype(np.float32, copy=True)

    if method == "amplitude_scaling":
        scale = rng.uniform(0.9, 1.1)
        return x * np.float32(scale)

    if method == "time_shift":
        max_shift = max(1, int(round(0.03 * x.shape[0])))
        shift = int(rng.integers(-max_shift, max_shift + 1))
        return shift_signal(x, shift)

    if method == "gaussian_noise":
        sigma = max(1e-6, float(x.std()) * 0.03)
        noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
        return x + noise

    if method == "channel_masking":
        channel = int(rng.integers(0, x.shape[1]))
        x[:, channel] = 0.0
        return x

    if method == "time_stretch":
        factor = float(rng.uniform(0.95, 1.05))
        return stretch_signal(x, factor)

    raise ValueError(f"Unsupported raw-signal augmentation: {method}")


def load_split_features(
    split_dir: Path,
    split_name: str,
    method: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one split and return original plus train-time augmented features."""
    original_x_list: list[np.ndarray] = []
    original_y_list: list[float] = []
    train_x_list: list[np.ndarray] = []
    train_y_list: list[float] = []

    for label in (0, 1):
        label_dir = split_dir / split_name / f"label_{label}"
        if not label_dir.exists():
            continue

        for csv_path in sorted(label_dir.glob("*.csv")):
            signal = load_csv12(csv_path)
            base_features = extract_file_features(signal, demean=True)
            original_x_list.append(base_features)
            original_y_list.append(float(label))

            if split_name == "train":
                train_x_list.append(base_features)
                train_y_list.append(float(label))
                if method != "mixup_features":
                    aug_signal = augment_signal(signal, method, rng)
                    aug_features = extract_file_features(aug_signal, demean=True)
                    train_x_list.append(aug_features)
                    train_y_list.append(float(label))

    if not original_x_list:
        raise RuntimeError(f"No labeled files found for split '{split_name}' in {split_dir}")

    original_x = np.stack(original_x_list, axis=0).astype(np.float32)
    original_y = np.asarray(original_y_list, dtype=np.float32)

    if split_name != "train":
        return original_x, original_y, original_x.copy(), original_y.copy()

    if method == "mixup_features":
        return build_mixup_train_features(original_x, original_y, rng)

    train_x = np.stack(train_x_list, axis=0).astype(np.float32)
    train_y = np.asarray(train_y_list, dtype=np.float32)
    return original_x, original_y, train_x, train_y


def build_mixup_train_features(
    original_x: np.ndarray,
    original_y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create one mixed feature sample per original train sample."""
    mixed_x_list = [original_x]
    mixed_y_list = [original_y]
    count = original_x.shape[0]

    # Mix in feature space only.
    index_a = np.arange(count)
    index_b = rng.permutation(count)
    lam = rng.beta(0.4, 0.4, size=count).astype(np.float32)
    lam = np.maximum(lam, 1.0 - lam)

    mixed_x = lam[:, None] * original_x[index_a] + (1.0 - lam[:, None]) * original_x[index_b]
    mixed_y = lam * original_y[index_a] + (1.0 - lam) * original_y[index_b]

    mixed_x_list.append(mixed_x.astype(np.float32))
    mixed_y_list.append(mixed_y.astype(np.float32))

    train_x = np.concatenate(mixed_x_list, axis=0).astype(np.float32)
    train_y = np.concatenate(mixed_y_list, axis=0).astype(np.float32)
    return original_x, original_y, train_x, train_y


@torch.no_grad()
def predict_probs(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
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
    if not metric_list:
        return {}
    summary = {}
    for key in metric_list[0].keys():
        values = [float(item[key]) for item in metric_list]
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary


def make_overall_summary(test_summary: dict[str, float]) -> dict[str, float]:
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


def train_one_fold(
    fold_name: str,
    split_dir: Path,
    checkpoint_path: Path,
    run_dir: Path,
    device: torch.device,
    method: str,
    method_seed: int,
) -> dict[str, dict[str, float]]:
    """Fine-tune one fold with one augmentation."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    input_dim = int(checkpoint["input_dim"])
    latent_dim = int(checkpoint["latent_dim"])
    scaler = load_scaler(checkpoint)

    autoencoder = PretrainAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    autoencoder.load_state_dict(checkpoint["model_state_dict"])
    model = FineTuneClassifier(autoencoder.encoder, latent_dim).to(device)

    fold_number = int(fold_name.split("_")[-1])
    rng = np.random.default_rng(method_seed + fold_number)

    train_eval_x_raw, train_eval_y, train_x_raw, train_y = load_split_features(split_dir, "train", method, rng)
    val_x_raw, val_y, _, _ = load_split_features(split_dir, "val", method, rng)
    test_x_raw, test_y, _, _ = load_split_features(split_dir, "test", method, rng)

    train_eval_x = apply_scaler(train_eval_x_raw, scaler)
    train_x = apply_scaler(train_x_raw, scaler)
    val_x = apply_scaler(val_x_raw, scaler)
    test_x = apply_scaler(test_x_raw, scaler)

    train_loader = DataLoader(NumpyDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(NumpyDataset(val_x, val_y), batch_size=BATCH_SIZE, shuffle=False)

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
            f"{method} {fold_name} epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f}"
        )

        if USE_EARLY_STOP and patience >= EARLY_STOP_PATIENCE:
            print(f"{method} {fold_name} early stop at epoch {epoch}")
            break

    best_state = torch.load(best_model_path, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])

    metrics = {
        "train": compute_binary_metrics(
            train_eval_y,
            predict_probs(model, train_eval_x, BATCH_SIZE, device),
            threshold=THRESHOLD,
        ),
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
                "augmentation": method,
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


def run_one_augmentation(method: str, device: torch.device) -> Path:
    """Run all folds for one augmentation method."""
    fold_dirs = sorted(path for path in CV_SPLIT_DIR.glob("fold_*") if path.is_dir())
    if not fold_dirs:
        raise RuntimeError(f"No fold directories found in {CV_SPLIT_DIR}")

    method_dir = TEST_ROOT_DIR / method
    method_dir.mkdir(parents=True, exist_ok=True)
    run_dir = method_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{method}"
    run_dir.mkdir(parents=True, exist_ok=False)

    all_metrics: dict[str, dict[str, dict[str, float]]] = {}
    grouped_metrics = {"train": [], "val": [], "test": []}

    for fold_dir in fold_dirs:
        fold_name = fold_dir.name
        checkpoint_path = PRETRAIN_CV_RUN_DIR / fold_name / "autoencoder.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing pretrained checkpoint for {fold_name}: {checkpoint_path}")

        fold_run_dir = run_dir / fold_name
        fold_run_dir.mkdir(parents=True, exist_ok=False)

        fold_metrics = train_one_fold(
            fold_name=fold_name,
            split_dir=fold_dir,
            checkpoint_path=checkpoint_path,
            run_dir=fold_run_dir,
            device=device,
            method=method,
            method_seed=SEED,
        )
        all_metrics[fold_name] = fold_metrics
        for split_name in ("train", "val", "test"):
            grouped_metrics[split_name].append(fold_metrics[split_name])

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
                "augmentation": method,
                "seed": SEED,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "use_early_stop": USE_EARLY_STOP,
                "early_stop_patience": EARLY_STOP_PATIENCE,
                "threshold": THRESHOLD,
                "device": str(device),
                "cv_root_dir": str(CV_SPLIT_DIR),
                "pretrain_ckpt_root": str(PRETRAIN_CV_RUN_DIR),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return run_dir


def write_short_report(result_dirs: list[Path]) -> None:
    """Write a short summary file after all runs finish."""
    rows = []
    for run_dir in result_dirs:
        summary = json.loads((run_dir / "cv_summary.json").read_text(encoding="utf-8"))
        overall = summary["overall"]
        rows.append(
            {
                "name": run_dir.parent.name,
                "f1_mean": float(overall["f1_mean"]),
                "accuracy_mean": float(overall["accuracy_mean"]),
                "precision_mean": float(overall["precision_mean"]),
                "recall_mean": float(overall["recall_mean"]),
            }
        )

    rows.sort(key=lambda item: item["f1_mean"], reverse=True)

    lines = [
        "Augmentation Test Report",
        "",
        "Ranking by CV test F1:",
    ]
    for idx, row in enumerate(rows, start=1):
        lines.append(
            f"{idx}. {row['name']}: f1={row['f1_mean']:.4f}, "
            f"acc={row['accuracy_mean']:.4f}, prec={row['precision_mean']:.4f}, "
            f"recall={row['recall_mean']:.4f}"
        )

    if rows:
        lines.extend(
            [
                "",
                f"Best: {rows[0]['name']}",
                "All runs used one augmentation at a time. Val/test were not augmented.",
            ]
        )

    report_path = TEST_ROOT_DIR / "augmentation_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    set_seed(SEED)
    device = choose_device(DEVICE)
    result_dirs = []

    for method in AUGMENTATIONS:
        print(f"=== Running augmentation: {method} ===")
        result_dirs.append(run_one_augmentation(method, device))

    write_short_report(result_dirs)
    print(f"Saved all augmentation results in: {TEST_ROOT_DIR}")


if __name__ == "__main__":
    main()
