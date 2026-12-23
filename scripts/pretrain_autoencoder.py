#!/usr/bin/env python3
"""Pretrain an autoencoder on unlabeled files."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT = Path(__file__).resolve().parents[1]

from scripts.models import PretrainAutoencoder
from scripts.shared import apply_scaler, choose_device, extract_file_features, fit_scaler, load_csv12, set_seed

matplotlib.use("Agg")
from matplotlib import pyplot as plt

# =========================
# CONFIG (edit this section)
# =========================
UNLABELED_DIR = PROJECT / "split/train_unlabeled"
CV_ROOT_DIR = PROJECT / "split/cv"
OUTPUT_DIR = PROJECT / "training_runs/pretrain_4folds"
USE_CROSS_VALIDATION = True
RUN_NAME = "ae_pretrain_basic"
SEED = 42
EPOCHS = 1000
BATCH_SIZE = 32
LR = 1e-3
LATENT_DIM = 32
NORM_METHOD = "minmax"
DEVICE = "auto"
# =========================


def save_loss_csv(path: Path, history: list[dict[str, float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "recon_loss"])
        writer.writeheader()
        writer.writerows(history)


def save_loss_plot(path: Path, history: list[dict[str, float]]) -> None:
    epochs = [int(row["epoch"]) for row in history]
    losses = [float(row["recon_loss"]) for row in history]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, losses, linewidth=2)
    ax.set_title("Pretrain Reconstruction Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_unlabeled_features(folder: Path) -> tuple[np.ndarray, int]:
    csv_paths = sorted(folder.glob("*.csv"))
    if not csv_paths:
        raise RuntimeError(f"No unlabeled files found in: {folder}")

    all_features = []
    for csv_path in csv_paths:
        signal = load_csv12(csv_path)
        features = extract_file_features(signal, demean=True)
        all_features.append(features)

    x_raw = np.stack(all_features).astype(np.float32)
    return x_raw, len(csv_paths)


def train_one_run(unlabeled_dir: Path, run_dir: Path, device: torch.device) -> dict[str, object]:
    x_raw, file_count = load_unlabeled_features(unlabeled_dir)
    scaler = fit_scaler(x_raw, method=NORM_METHOD)
    x = apply_scaler(x_raw, scaler)

    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(x))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = PretrainAutoencoder(input_dim=x.shape[1], latent_dim=LATENT_DIM).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history: list[dict[str, float]] = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_items = 0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

            batch_size = xb.size(0)
            total_loss += float(loss.item()) * batch_size
            total_items += batch_size

        epoch_loss = total_loss / max(1, total_items)
        history.append({"epoch": epoch, "recon_loss": epoch_loss})
        print(f"epoch={epoch:03d} recon_loss={epoch_loss:.6f}")

    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": int(x.shape[1]),
        "latent_dim": int(LATENT_DIM),
        "scaler": {
            "method": str(scaler["method"]),
            **{key: np.asarray(value, dtype=np.float32).tolist() for key, value in scaler.items() if key != "method"},
        },
    }
    torch.save(checkpoint, run_dir / "autoencoder.pt")

    save_loss_csv(run_dir / "loss_history.csv", history)
    save_loss_plot(run_dir / "learning_curve.png", history)
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    config = {
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "latent_dim": LATENT_DIM,
        "norm_method": NORM_METHOD,
        "n_files": file_count,
        "device": str(device),
        "unlabeled_dir": str(unlabeled_dir),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved pretrain output to: {run_dir}")
    return config


def main() -> None:
    set_seed(SEED)
    device = choose_device(DEVICE)

    if USE_CROSS_VALIDATION:
        fold_dirs = sorted(path for path in CV_ROOT_DIR.glob("fold_*") if path.is_dir())
        if not fold_dirs:
            raise RuntimeError(f"No fold directories found in {CV_ROOT_DIR}. Run create_splits.py first.")

        run_root = OUTPUT_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{RUN_NAME}"
        run_root.mkdir(parents=True, exist_ok=False)
        summary = {"use_cross_validation": True, "folds": {}}

        for fold_dir in fold_dirs:
            fold_run_dir = run_root / fold_dir.name
            fold_config = train_one_run(fold_dir / "train_unlabeled", fold_run_dir, device)
            summary["folds"][fold_dir.name] = fold_config

        (run_root / "cv_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    run_dir = OUTPUT_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{RUN_NAME}"
    train_one_run(UNLABELED_DIR, run_dir, device)


if __name__ == "__main__":
    main()
