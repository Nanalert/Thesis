#!/usr/bin/env python3
"""ADDC-Net style denoising + classification test.

This mimics the Nature Scientific Reports ADDC-Net paper as much as possible.

Paper idea:
- Attention Dual-Dilated CNN.
- Two CNN branches.
- One branch uses attention.
- Dilated convolutions increase receptive field.
- Residual learning predicts noise, then denoised = noisy - predicted_noise.

Our limitation:
- The paper has clean/noisy seismic pairs.
- Our data has no true clean signal.
- So clean targets are fold-training signals and noisy inputs are made by adding synthetic noise.

Classification test:
- raw peak-centered features
- ADDC-denoised peak-centered features
- raw + ADDC-denoised features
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
    basic_features,
    binary_metrics,
    list_labeled,
    list_unlabeled,
    load_csv12,
    loader,
    save_json,
    set_seed,
    tune_threshold,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EXPERIMENT_NAME = "13_addc_denoising_classification"
FOLDS = [1, 2, 3, 4]
CHANNEL_SET = TOP4_CHANNELS
FIXED_LENGTH = 512
PEAK_WINDOW_ROWS = 1000
DENOISER_EPOCHS = 60
CLASSIFIER_EPOCHS = 80
BATCH_SIZE = 8
DENOISER_BATCH_SIZE = 32
LR_DENOISER = 0.001
LR_CLASSIFIER = 0.001
FEATURE_CHANNELS = 32
# =========================


class ChannelAttention1D(nn.Module):
    """Simple attention block similar in spirit to CBAM channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.net = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: batch, channels, time
        avg = x.mean(dim=-1)
        weight = self.net(avg).unsqueeze(-1)
        return x * weight


class SpatialAttention1D(nn.Module):
    """Simple time attention: tells the model which time positions matter."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(2, 1, kernel_size=7, padding=3), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.max(dim=1, keepdim=True).values
        weight = self.conv(torch.cat([avg, mx], dim=1))
        return x * weight


class AttentionBlock1D(nn.Module):
    """Channel attention + time attention."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel = ChannelAttention1D(channels)
        self.spatial = SpatialAttention1D()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class DilatedBlock1D(nn.Module):
    """Convolution block with dilation to see a wider time area."""

    def __init__(self, channels: int, dilation: int, use_attention: bool) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.attn = AttentionBlock1D(channels) if use_attention else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(self.conv(x))


class ADDCNet1D(nn.Module):
    """Small 1D version of Attention Dual-Dilated CNN for our signal files."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Conv1d(channels, FEATURE_CHANNELS, 3, padding=1), nn.ReLU())
        dilations = [2, 3, 4, 5, 4, 3, 2]
        self.upper = nn.Sequential(*[DilatedBlock1D(FEATURE_CHANNELS, d, True) for d in dilations])
        self.lower = nn.Sequential(*[DilatedBlock1D(FEATURE_CHANNELS, d, False) for d in dilations])
        self.fuse = nn.Sequential(
            nn.Conv1d(FEATURE_CHANNELS * 2, FEATURE_CHANNELS, 3, padding=1),
            nn.BatchNorm1d(FEATURE_CHANNELS),
            nn.ReLU(),
            nn.Conv1d(FEATURE_CHANNELS, channels, 3, padding=1),
        )

    def forward(self, noisy: torch.Tensor) -> torch.Tensor:
        feat = self.input(noisy)
        upper = self.upper(feat)
        lower = self.lower(feat)
        predicted_noise = self.fuse(torch.cat([upper, lower], dim=1))
        return predicted_noise


class MLPClassifier(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def peak_center_crop(x: np.ndarray, channels: list[int]) -> np.ndarray:
    # Use selected channels to find the strongest local event.
    score = np.abs(x[:, channels]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return resize_signal(x[start:end], FIXED_LENGTH)


def load_stack(paths: list[Path], channels: list[int] = CHANNEL_SET) -> np.ndarray:
    xs = []
    for p in paths:
        x = peak_center_crop(load_csv12(p), channels)
        xs.append(x[:, channels].T)
    return np.stack(xs).astype(np.float32)


def normalize_with_train(train: np.ndarray, *others: np.ndarray):
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = np.where(train.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, train.std(axis=(0, 2), keepdims=True))
    normed = [((x - mean) / std).astype(np.float32) for x in (train, *others)]
    scaler = {"method": "train_zscore_per_channel", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}
    return (*normed, scaler)


def make_synthetic_noisy(clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Noise types are intentionally simple and random, because we do not know true field noise.
    white = torch.randn_like(clean)
    smooth = torch.randn_like(clean)
    smooth = nn.functional.avg_pool1d(smooth, kernel_size=9, stride=1, padding=4)
    strength = torch.empty(clean.shape[0], 1, 1, device=clean.device).uniform_(0.05, 0.35)
    noise = 0.7 * white + 0.3 * smooth
    noise = noise * clean.std(dim=(1, 2), keepdim=True).clamp_min(1e-6) * strength
    noisy = clean + noise
    return noisy, noise


def train_denoiser(train_clean: np.ndarray, val_clean: np.ndarray, out_dir: Path, seed: int) -> ADDCNet1D:
    set_seed(seed)
    model = ADDCNet1D(train_clean.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_DENOISER, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    train_loader = DataLoader(TensorDataset(torch.tensor(train_clean, dtype=torch.float32)), batch_size=DENOISER_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(val_clean, dtype=torch.float32)), batch_size=DENOISER_BATCH_SIZE, shuffle=False)
    best_val = float("inf")

    for epoch in range(1, DENOISER_EPOCHS + 1):
        model.train()
        train_losses = []
        for (clean,) in train_loader:
            clean = clean.to(DEVICE)
            noisy, noise = make_synthetic_noisy(clean)
            opt.zero_grad()
            pred_noise = model(noisy)
            loss = loss_fn(pred_noise, noise)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (clean,) in val_loader:
                clean = clean.to(DEVICE)
                noisy, noise = make_synthetic_noisy(clean)
                val_losses.append(float(loss_fn(model(noisy), noise).item()))
        val_loss = float(np.mean(val_losses))
        append_epoch(out_dir / "denoiser_epoch_log.csv", {
            "epoch": epoch,
            "train_noise_mse": float(np.mean(train_losses)),
            "val_noise_mse": val_loss,
        })
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out_dir / "denoiser_model.pt")

    model.load_state_dict(torch.load(out_dir / "denoiser_model.pt", map_location=DEVICE))
    return model


def denoise_stack(model: ADDCNet1D, x: np.ndarray) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(x), 32):
            noisy = torch.tensor(x[start:start + 32], dtype=torch.float32, device=DEVICE)
            pred_noise = model(noisy)
            clean = noisy - pred_noise
            outs.append(clean.cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def feature_scale(train: np.ndarray, val: np.ndarray, test: np.ndarray):
    f_train = basic_features(train)
    f_val = basic_features(val)
    f_test = basic_features(test)
    mean = f_train.mean(axis=0, keepdims=True)
    std = np.where(f_train.std(axis=0, keepdims=True) < 1e-6, 1e-6, f_train.std(axis=0, keepdims=True))
    return ((f_train - mean) / std).astype(np.float32), ((f_val - mean) / std).astype(np.float32), ((f_test - mean) / std).astype(np.float32)


def train_classifier(x_train, y_train, x_val, y_val, out_dir: Path, seed: int):
    set_seed(seed)
    model = MLPClassifier(x_train.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_CLASSIFIER, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, CLASSIFIER_EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in loader(x_train, y_train, BATCH_SIZE, True):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses, val_probs, val_true = [], [], []
        with torch.no_grad():
            for xb, yb in loader(x_val, y_val, BATCH_SIZE, False):
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(float(loss_fn(logits, yb).item()))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_true.extend(yb.cpu().numpy().tolist())
        val_loss = float(np.mean(val_losses))
        threshold = tune_threshold(np.asarray(val_true), np.asarray(val_probs))
        append_epoch(out_dir / "classifier_epoch_log.csv", {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_f1_fixed_0_5": binary_metrics(np.asarray(val_true), np.asarray(val_probs), 0.5)["f1"],
            "val_f1_tuned": binary_metrics(np.asarray(val_true), np.asarray(val_probs), threshold)["f1"],
            "val_threshold": threshold,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "classifier_model.pt")

    model.load_state_dict(torch.load(out_dir / "classifier_model.pt", map_location=DEVICE))
    return model, best_val, best_epoch


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader(x, y, BATCH_SIZE, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for fold in FOLDS:
        train_paths, y_train = list_labeled(fold, "train")
        val_paths, y_val = list_labeled(fold, "val")
        test_paths, y_test = list_labeled(fold, "test")
        unlabeled_paths = list_unlabeled(fold)

        train_raw = load_stack(train_paths)
        val_raw = load_stack(val_paths)
        test_raw = load_stack(test_paths)
        unlabeled_raw = load_stack(unlabeled_paths) if unlabeled_paths else np.zeros((0, len(CHANNEL_SET), FIXED_LENGTH), dtype=np.float32)

        if len(unlabeled_raw):
            denoiser_train_raw = np.concatenate([train_raw, unlabeled_raw], axis=0)
        else:
            denoiser_train_raw = train_raw
        denoiser_train, train_norm, val_norm, test_norm, scaler = normalize_with_train(denoiser_train_raw, train_raw, val_raw, test_raw)

        # Small validation set for synthetic denoiser training comes from train split only.
        split = max(1, int(0.8 * len(denoiser_train)))
        den_train_clean = denoiser_train[:split]
        den_val_clean = denoiser_train[split:] if split < len(denoiser_train) else denoiser_train[:1]

        for run_name, seed in SEED_RUNS:
            run_root = OUT_ROOT / EXPERIMENT_NAME / f"fold_{fold:02d}" / run_name
            run_root.mkdir(parents=True, exist_ok=True)
            save_json(run_root / "config.json", {
                "experiment": EXPERIMENT_NAME,
                "paper_mimicked": "Attention Dual-Dilated CNN seismic denoising paper",
                "fold": fold,
                "seed": seed,
                "channels": CHANNEL_SET,
                "crop": "peak_centered_window",
                "denoiser_epochs": DENOISER_EPOCHS,
                "classifier_epochs": CLASSIFIER_EPOCHS,
                "normalization": scaler,
                "denoiser_train_files": [p.name for p in train_paths + unlabeled_paths],
                "train_files": [p.name for p in train_paths],
                "val_files": [p.name for p in val_paths],
                "test_files": [p.name for p in test_paths],
                "note": "Clean/noisy pairs are synthetic because true clean targets do not exist in this dataset.",
            })

            denoiser = train_denoiser(den_train_clean, den_val_clean, run_root, seed)
            train_denoised = denoise_stack(denoiser, train_norm)
            val_denoised = denoise_stack(denoiser, val_norm)
            test_denoised = denoise_stack(denoiser, test_norm)

            variants = {
                "raw_peak_centered": (train_norm, val_norm, test_norm),
                "addc_denoised_peak_centered": (train_denoised, val_denoised, test_denoised),
                "raw_plus_addc_denoised_features": (
                    np.concatenate([train_norm, train_denoised], axis=1),
                    np.concatenate([val_norm, val_denoised], axis=1),
                    np.concatenate([test_norm, test_denoised], axis=1),
                ),
            }

            for variant, (tr, va, te) in variants.items():
                out_dir = run_root / variant
                out_dir.mkdir(parents=True, exist_ok=True)
                x_train, x_val, x_test = feature_scale(tr, va, te)
                clf, best_val, best_epoch = train_classifier(x_train, y_train, x_val, y_val, out_dir, seed)
                val_prob = predict(clf, x_val, y_val)
                test_prob = predict(clf, x_test, y_test)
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
    print(json.dumps(rows[-6:], indent=2))


if __name__ == "__main__":
    main()
