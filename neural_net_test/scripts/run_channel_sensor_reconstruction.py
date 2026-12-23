#!/usr/bin/env python3
"""Experiment 3: reconstruct missing channels or one sensor from the others."""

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

from neural_net_test.scripts.common_nn import (
    TOP4_CHANNELS,
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    ChannelReconstructionCNN,
    DenseAutoencoder,
    append_epoch,
    list_all_split_files,
    load_signal_stack,
    loader,
    normalize_by_train,
    regression_metrics,
    save_json,
    set_seed,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
FOLDS = [1, 2, 3, 4]
ARCHITECTURES = ["cnn_reconstruct", "mlp_reconstruct"]
TASKS = {
    "predict_sensor_2_from_sensor_1_3": {"input": [0, 1, 2, 3, 8, 9, 10, 11], "target": [4, 5, 6, 7]},
    "predict_top4_from_other8": {"input": [i for i in range(12) if i not in TOP4_CHANNELS], "target": TOP4_CHANNELS},
}
# =========================


class MLPReconstructor(nn.Module):
    def __init__(self, input_shape: tuple[int, int], output_shape: tuple[int, int]) -> None:
        super().__init__()
        self.output_shape = output_shape
        in_dim = int(np.prod(input_shape))
        out_dim = int(np.prod(output_shape))
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1)).reshape(x.shape[0], *self.output_shape)


def train_one(model: nn.Module, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, out_dir) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in loader(x_train, y_train, BATCH_SIZE):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in loader(x_val, y_val, BATCH_SIZE, False):
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_losses.append(float(loss_fn(model(xb), yb).item()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        append_epoch(out_dir / "epoch_log.csv", {"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out_dir / "model.pt")
    return best_val


def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    preds = []
    ys = []
    model.eval()
    with torch.no_grad():
        for xb, yb in loader(x, y, BATCH_SIZE, False):
            preds.append(model(xb.to(DEVICE)).cpu().numpy())
            ys.append(yb.numpy())
    return regression_metrics(np.concatenate(ys), np.concatenate(preds))


def main() -> None:
    rows = []
    for task_name, task in TASKS.items():
        for arch in ARCHITECTURES:
            for fold in FOLDS:
                paths = list_all_split_files(fold, include_test=False)
                x_all = load_signal_stack(paths, None)
                rng = np.random.default_rng(42)
                order = rng.permutation(len(x_all))
                split_at = max(1, int(len(x_all) * 0.8))
                train_idx, val_idx = order[:split_at], order[split_at:]
                x_train_all, x_val_all = x_all[train_idx], x_all[val_idx]
                x_train_all, x_val_all, scaler = normalize_by_train(x_train_all, x_val_all)

                x_train = x_train_all[:, task["input"], :]
                y_train = x_train_all[:, task["target"], :]
                x_val = x_val_all[:, task["input"], :]
                y_val = x_val_all[:, task["target"], :]

                for run_name, seed in SEED_RUNS:
                    set_seed(seed)
                    out_dir = OUT_ROOT / "03_channel_sensor_reconstruction" / task_name / arch / f"fold_{fold:02d}" / run_name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    if arch == "cnn_reconstruct":
                        make_model = lambda: ChannelReconstructionCNN(x_train.shape[1], y_train.shape[1]).to(DEVICE)
                    elif arch == "mlp_reconstruct":
                        make_model = lambda: MLPReconstructor(tuple(x_train.shape[1:]), tuple(y_train.shape[1:])).to(DEVICE)
                    else:
                        raise ValueError(arch)
                    save_json(out_dir / "config.json", {
                        "experiment": "channel_sensor_reconstruction",
                        "task": task_name,
                        "architecture": arch,
                        "fold": fold,
                        "seed": seed,
                        "epochs": EPOCHS,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "input_channels": task["input"],
                        "target_channels": task["target"],
                        "normalization": scaler,
                        "files": [p.name for p in paths],
                    })
                    model = make_model()
                    best_val = train_one(model, x_train, y_train, x_val, y_val, out_dir)
                    model = make_model()
                    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
                    metrics = {"best_val_mse": best_val, "val_metrics": evaluate(model, x_val, y_val)}
                    save_json(out_dir / "metrics.json", metrics)
                    rows.append({"task": task_name, "arch": arch, "fold": fold, "run": run_name, "seed": seed, **metrics["val_metrics"]})
    save_json(OUT_ROOT / "03_channel_sensor_reconstruction" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
