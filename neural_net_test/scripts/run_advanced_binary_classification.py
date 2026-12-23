#!/usr/bin/env python3
"""Advanced neural-network binary classification tests.

This keeps the same data rule as the previous binary experiment:
- 4-fold CV
- top-4 selected channels
- z-score normalization fitted on training data only
- repeated seed runs
- every run saves config, epoch CSV, metrics, and model checkpoint
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    threshold_metrics,
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    append_epoch,
    binary_metrics,
    list_labeled,
    load_signal_stack,
    loader,
    normalize_train_val_test,
    save_json,
    set_seed,
    tune_threshold,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
CHANNEL_SET = TOP4_CHANNELS
FOLDS = [1, 2, 3, 4]
PATIENCE = 15

# Each config changes architecture/components while keeping data handling fixed.
CONFIGS = [
    {"name": "resnet_relu_maxpool_bce", "model": "resnet", "activation": "relu", "downsample": "maxpool", "loss": "bce"},
    {"name": "resnet_gelu_maxpool_bce", "model": "resnet", "activation": "gelu", "downsample": "maxpool", "loss": "bce"},
    {"name": "resnet_elu_maxpool_bce", "model": "resnet", "activation": "elu", "downsample": "maxpool", "loss": "bce"},
    {"name": "resnet_gelu_avgpool_bce", "model": "resnet", "activation": "gelu", "downsample": "avgpool", "loss": "bce"},
    {"name": "resnet_gelu_stride_bce", "model": "resnet", "activation": "gelu", "downsample": "stride", "loss": "bce"},
    {"name": "resnet_gelu_maxpool_focal", "model": "resnet", "activation": "gelu", "downsample": "maxpool", "loss": "focal"},
    {"name": "inception_gelu_bce", "model": "inception", "activation": "gelu", "downsample": "none", "loss": "bce"},
    {"name": "inception_relu_bce", "model": "inception", "activation": "relu", "downsample": "none", "loss": "bce"},
    {"name": "cnn_attention_gelu_bce", "model": "attention", "activation": "gelu", "downsample": "maxpool", "loss": "bce"},
    {"name": "tcn_gelu_bce", "model": "tcn", "activation": "gelu", "downsample": "none", "loss": "bce"},
]
# =========================


def act(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(name)


class FocalLoss(nn.Module):
    """Binary focal loss, useful when the model over-focuses on easy samples."""

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = self.bce(logits, target)
        prob = torch.sigmoid(logits)
        pt = torch.where(target == 1, prob, 1 - prob)
        return (((1 - pt) ** self.gamma) * bce).mean()


class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, activation: str, downsample: str) -> None:
        super().__init__()
        padding = kernel // 2
        stride = 2 if downsample == "stride" else 1
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=padding, stride=stride),
            nn.BatchNorm1d(out_ch),
            act(activation),
            nn.Conv1d(out_ch, out_ch, kernel, padding=padding),
            nn.BatchNorm1d(out_ch),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, 1, stride=stride) if in_ch != out_ch or stride != 1 else nn.Identity()
        self.after = act(activation)
        if downsample == "maxpool":
            self.pool = nn.MaxPool1d(2)
        elif downsample == "avgpool":
            self.pool = nn.AvgPool1d(2)
        else:
            self.pool = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.after(self.conv(x) + self.skip(x))
        return self.pool(y)


class ResNet1D(nn.Module):
    def __init__(self, channels: int, activation: str, downsample: str) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ResidualBlock1D(channels, 32, 9, activation, downsample),
            ResidualBlock1D(32, 64, 7, activation, downsample),
            ResidualBlock1D(64, 96, 5, activation, "none"),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class InceptionBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, activation: str) -> None:
        super().__init__()
        branch = out_ch // 4
        self.b1 = nn.Conv1d(in_ch, branch, 3, padding=1)
        self.b2 = nn.Conv1d(in_ch, branch, 9, padding=4)
        self.b3 = nn.Conv1d(in_ch, branch, 21, padding=10)
        self.b4 = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, branch, 1))
        self.bn = nn.BatchNorm1d(branch * 4)
        self.activation = act(activation)
        self.skip = nn.Conv1d(in_ch, branch * 4, 1) if in_ch != branch * 4 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.activation(self.bn(y) + self.skip(x))


class InceptionNet1D(nn.Module):
    def __init__(self, channels: int, activation: str) -> None:
        super().__init__()
        self.net = nn.Sequential(
            InceptionBlock1D(channels, 64, activation),
            InceptionBlock1D(64, 64, activation),
            InceptionBlock1D(64, 96, activation),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class AttentionCNN1D(nn.Module):
    def __init__(self, channels: int, activation: str) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 48, 9, padding=4), nn.BatchNorm1d(48), act(activation), nn.MaxPool1d(2),
            nn.Conv1d(48, 96, 7, padding=3), nn.BatchNorm1d(96), act(activation), nn.MaxPool1d(2),
        )
        self.attn = nn.Sequential(nn.Conv1d(96, 32, 1), act(activation), nn.Conv1d(32, 1, 1), nn.Softmax(dim=-1))
        self.head = nn.Sequential(nn.Dropout(0.30), nn.Linear(96, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        w = self.attn(f)
        pooled = (f * w).sum(dim=-1)
        return self.head(pooled).squeeze(1)


class TCNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int, activation: str) -> None:
        super().__init__()
        padding = dilation * 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 5, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_ch),
            act(activation),
            nn.Conv1d(out_ch, out_ch, 5, padding=padding, dilation=dilation),
            nn.BatchNorm1d(out_ch),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.activation = act(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        # Remove extra padded length so residual shapes match exactly.
        if y.shape[-1] != x.shape[-1]:
            diff = y.shape[-1] - x.shape[-1]
            y = y[..., diff // 2: diff // 2 + x.shape[-1]]
        return self.activation(y + self.skip(x))


class TCNClassifier(nn.Module):
    def __init__(self, channels: int, activation: str) -> None:
        super().__init__()
        self.net = nn.Sequential(
            TCNBlock(channels, 32, 1, activation),
            TCNBlock(32, 64, 2, activation),
            TCNBlock(64, 96, 4, activation),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def make_model(cfg: dict[str, str], channels: int) -> nn.Module:
    if cfg["model"] == "resnet":
        return ResNet1D(channels, cfg["activation"], cfg["downsample"]).to(DEVICE)
    if cfg["model"] == "inception":
        return InceptionNet1D(channels, cfg["activation"]).to(DEVICE)
    if cfg["model"] == "attention":
        return AttentionCNN1D(channels, cfg["activation"]).to(DEVICE)
    if cfg["model"] == "tcn":
        return TCNClassifier(channels, cfg["activation"]).to(DEVICE)
    raise ValueError(cfg["model"])


def make_loss(name: str) -> nn.Module:
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "focal":
        return FocalLoss(gamma=2.0)
    raise ValueError(name)


def train_one(model: nn.Module, loss_fn: nn.Module, train_loader, val_loader, out_dir: Path) -> tuple[float, int]:
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        val_probs = []
        val_targets = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(float(loss_fn(logits, yb).item()))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_targets.extend(yb.cpu().numpy().tolist())

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)
        val_default = binary_metrics(np.asarray(val_targets), np.asarray(val_probs), 0.5)
        val_tuned_threshold = tune_threshold(np.asarray(val_targets), np.asarray(val_probs))
        val_tuned = binary_metrics(np.asarray(val_targets), np.asarray(val_probs), val_tuned_threshold)
        append_epoch(out_dir / "epoch_log.csv", {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_f1_fixed_0_5": val_default["f1"],
            "val_f1_tuned": val_tuned["f1"],
            "val_tuned_threshold": val_tuned_threshold,
            "learning_rate": opt.param_groups[0]["lr"],
        })

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break

    return best_val, best_epoch


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader(x, y, batch_size=BATCH_SIZE, shuffle=False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    all_rows = []
    for cfg in CONFIGS:
        for fold in FOLDS:
            train_paths, y_train = list_labeled(fold, "train")
            val_paths, y_val = list_labeled(fold, "val")
            test_paths, y_test = list_labeled(fold, "test")

            x_train = load_signal_stack(train_paths, CHANNEL_SET)
            x_val = load_signal_stack(val_paths, CHANNEL_SET)
            x_test = load_signal_stack(test_paths, CHANNEL_SET)
            x_train, x_val, x_test, scaler = normalize_train_val_test(x_train, x_val, x_test)

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / "04_advanced_binary_classification" / cfg["name"] / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": "advanced_binary_classification",
                    **cfg,
                    "fold": fold,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "patience": PATIENCE,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "channels": CHANNEL_SET,
                    "normalization": scaler,
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })

                model = make_model(cfg, x_train.shape[1])
                loss_fn = make_loss(cfg["loss"])
                best_val, best_epoch = train_one(model, loss_fn, loader(x_train, y_train, BATCH_SIZE), loader(x_val, y_val, BATCH_SIZE, False), out_dir)

                model = make_model(cfg, x_train.shape[1])
                model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
                val_prob = predict(model, x_val, y_val)
                test_prob = predict(model, x_test, y_test)

                metrics = {
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, val_prob, y_test, test_prob),
                }
                save_json(out_dir / "metrics.json", metrics)

                row = {
                    "config": cfg["name"],
                    "model": cfg["model"],
                    "activation": cfg["activation"],
                    "downsample": cfg["downsample"],
                    "loss": cfg["loss"],
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val,
                    "test_f1_fixed_0_5": metrics["test_fixed_0_5"]["f1"],
                    "test_accuracy_fixed_0_5": metrics["test_fixed_0_5"]["accuracy"],
                    "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                    "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"],
                    "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"],
                    "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"],
                    "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"],
                }
                all_rows.append(row)

    save_json(OUT_ROOT / "04_advanced_binary_classification" / "summary.json", all_rows)
    print(json.dumps(all_rows[-5:], indent=2))


if __name__ == "__main__":
    main()
