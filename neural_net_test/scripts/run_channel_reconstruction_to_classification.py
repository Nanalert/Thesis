#!/usr/bin/env python3
"""Channel reconstruction adapted to binary classification.

Tests two ways:
1. pretrain_then_classify:
   - Train encoder to reconstruct top-4 channels from the other 8 channels.
   - Reuse encoder and add classifier head.
   - Final classifier input = other 8 channels.

2. reconstruct_then_classify:
   - Train reconstruction model to predict top-4 channels from other 8 channels.
   - Classifier input = original other 8 channels + reconstructed top-4 channels.
   - This gives the classifier a full 12-channel-like signal.

Important:
- Reconstruction pretraining uses fold train labeled files + fold train_unlabeled files only.
- Validation/test files are not used for reconstruction training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    resize_signal,
    threshold_metrics,
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    append_epoch,
    binary_metrics,
    list_labeled,
    list_unlabeled,
    load_csv12,
    save_json,
    set_seed,
    tune_threshold,
)
from neural_net_test.scripts.run_advanced_binary_classification import InceptionNet1D

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EXPERIMENT_NAME = "17_channel_reconstruction_to_classification"
FOLDS = [1, 2, 3, 4]
FIXED_LENGTH = 512
PEAK_WINDOW_ROWS = 1000
TARGET_CHANNELS = TOP4_CHANNELS
INPUT_CHANNELS = [c for c in range(12) if c not in TARGET_CHANNELS]
RECON_EPOCHS = 80
CLASSIFIER_EPOCHS = 80
BATCH_SIZE = 8
RECON_BATCH_SIZE = 16
LR_RECON = 0.001
LR_CLASSIFIER = 0.001
# =========================

VARIANTS = ["pretrain_then_classify", "reconstruct_then_classify"]


class ReconstructionEncoder(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, 9, padding=4), nn.BatchNorm1d(32), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChannelReconstructor(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.encoder = ReconstructionEncoder(in_channels)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(96, 64, 5, padding=2), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(64, 32, 7, padding=3), nn.GELU(),
            nn.Conv1d(32, out_channels, 9, padding=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class EncoderClassifier(nn.Module):
    def __init__(self, encoder: ReconstructionEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Conv1d(96, 96, 5, padding=2), nn.BatchNorm1d(96), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.30), nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(1)


def peak_crop(x: np.ndarray) -> np.ndarray:
    score = np.abs(x[:, TARGET_CHANNELS]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return resize_signal(x[start:end], FIXED_LENGTH)


def load_full_stack(paths: list[Path]) -> np.ndarray:
    xs = []
    for p in paths:
        xs.append(peak_crop(load_csv12(p)).T)
    return np.stack(xs).astype(np.float32)


def split_input_target(full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return full[:, INPUT_CHANNELS, :], full[:, TARGET_CHANNELS, :]


def normalize_full(pre_full: np.ndarray, train_full: np.ndarray, val_full: np.ndarray, test_full: np.ndarray):
    mean = pre_full.mean(axis=(0, 2), keepdims=True)
    std = np.where(pre_full.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, pre_full.std(axis=(0, 2), keepdims=True))
    normed = [((x - mean) / std).astype(np.float32) for x in [pre_full, train_full, val_full, test_full]]
    scaler = {"method": "pretrain_zscore_full12", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}
    return (*normed, scaler)


def dl(x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool):
    xt = torch.tensor(x, dtype=torch.float32)
    if y is None:
        return DataLoader(TensorDataset(xt), batch_size=batch_size, shuffle=shuffle)
    return DataLoader(TensorDataset(xt, torch.tensor(y, dtype=torch.float32)), batch_size=batch_size, shuffle=shuffle)


def train_reconstructor(x_pre: np.ndarray, y_pre: np.ndarray, out_dir: Path) -> ChannelReconstructor:
    model = ChannelReconstructor(x_pre.shape[1], y_pre.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_RECON, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    loader = dl(x_pre, y_pre, RECON_BATCH_SIZE, True)
    best = float("inf")
    for epoch in range(1, RECON_EPOCHS + 1):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses))
        append_epoch(out_dir / "reconstruction_epoch_log.csv", {"epoch": epoch, "train_mse": mean_loss})
        if mean_loss < best:
            best = mean_loss
            torch.save(model.state_dict(), out_dir / "reconstructor.pt")
    model.load_state_dict(torch.load(out_dir / "reconstructor.pt", map_location=DEVICE))
    return model


def reconstruct(model: ChannelReconstructor, x: np.ndarray) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for xb, _ in dl(x, np.zeros(len(x), dtype=np.float32), RECON_BATCH_SIZE, False):
            outs.append(model(xb.to(DEVICE)).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def train_classifier(model: nn.Module, x_train, y_train, x_val, y_val, out_dir: Path):
    opt = torch.optim.AdamW(model.parameters(), lr=LR_CLASSIFIER, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = dl(x_train, y_train, BATCH_SIZE, True)
    val_loader = dl(x_val, y_val, BATCH_SIZE, False)
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, CLASSIFIER_EPOCHS + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        model.eval()
        val_losses, probs, ys = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(float(loss_fn(logits, yb).item()))
                probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                ys.extend(yb.cpu().numpy().tolist())
        val_loss = float(np.mean(val_losses))
        threshold = tune_threshold(np.asarray(ys), np.asarray(probs))
        append_epoch(out_dir / "classifier_epoch_log.csv", {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_loss": val_loss,
            "val_f1_tuned": binary_metrics(np.asarray(ys), np.asarray(probs), threshold)["f1"],
            "val_threshold": threshold,
        })
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "classifier.pt")
    model.load_state_dict(torch.load(out_dir / "classifier.pt", map_location=DEVICE))
    return model, best, best_epoch


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in dl(x, y, BATCH_SIZE, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for fold in FOLDS:
        train_paths, y_train = list_labeled(fold, "train")
        val_paths, y_val = list_labeled(fold, "val")
        test_paths, y_test = list_labeled(fold, "test")
        unlabeled_paths = list_unlabeled(fold)
        pre_paths = train_paths + unlabeled_paths

        pre_full_raw = load_full_stack(pre_paths)
        train_full_raw = load_full_stack(train_paths)
        val_full_raw = load_full_stack(val_paths)
        test_full_raw = load_full_stack(test_paths)
        pre_full, train_full, val_full, test_full, scaler = normalize_full(pre_full_raw, train_full_raw, val_full_raw, test_full_raw)

        x_pre, y_pre = split_input_target(pre_full)
        x_train, y_train_recon = split_input_target(train_full)
        x_val, y_val_recon = split_input_target(val_full)
        x_test, y_test_recon = split_input_target(test_full)

        for run_name, seed in SEED_RUNS:
            set_seed(seed)
            recon_dir = OUT_ROOT / EXPERIMENT_NAME / "reconstructors" / f"fold_{fold:02d}" / run_name
            recon_dir.mkdir(parents=True, exist_ok=True)
            reconstructor = train_reconstructor(x_pre, y_pre, recon_dir)
            encoder_state = {k: v.detach().cpu() for k, v in reconstructor.encoder.state_dict().items()}

            for variant in VARIANTS:
                out_dir = OUT_ROOT / EXPERIMENT_NAME / variant / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": EXPERIMENT_NAME,
                    "variant": variant,
                    "fold": fold,
                    "seed": seed,
                    "target_channels": TARGET_CHANNELS,
                    "input_channels": INPUT_CHANNELS,
                    "normalization": scaler,
                    "pretrain_files": [p.name for p in pre_paths],
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })

                if variant == "pretrain_then_classify":
                    encoder = ReconstructionEncoder(x_train.shape[1]).to(DEVICE)
                    encoder.load_state_dict(encoder_state)
                    clf = EncoderClassifier(encoder).to(DEVICE)
                    train_x, val_x, test_x = x_train, x_val, x_test
                elif variant == "reconstruct_then_classify":
                    rec_train = reconstruct(reconstructor, x_train)
                    rec_val = reconstruct(reconstructor, x_val)
                    rec_test = reconstruct(reconstructor, x_test)
                    train_x = np.concatenate([x_train, rec_train], axis=1)
                    val_x = np.concatenate([x_val, rec_val], axis=1)
                    test_x = np.concatenate([x_test, rec_test], axis=1)
                    clf = InceptionNet1D(train_x.shape[1], "gelu").to(DEVICE)
                else:
                    raise ValueError(variant)

                clf, best_val, best_epoch = train_classifier(clf, train_x, y_train, val_x, y_val, out_dir)
                val_prob = predict(clf, val_x, y_val)
                test_prob = predict(clf, test_x, y_test)
                metrics = {
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, val_prob, y_test, test_prob),
                }
                save_json(out_dir / "metrics.json", metrics)
                rows.append({
                    "variant": variant,
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val,
                    "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                    "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"],
                    "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"],
                    "test_recall_tuned": metrics["test_tuned_threshold"]["recall"],
                    "test_specificity_tuned": metrics["test_tuned_threshold"]["specificity"],
                    "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"],
                    "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"],
                })
    save_json(OUT_ROOT / EXPERIMENT_NAME / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
