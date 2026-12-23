#!/usr/bin/env python3
"""Combined method tests.

Purpose:
- Test useful combinations that were not fully tested before.
- Keep split, seeds, metrics, and saving format the same.

Main baseline:
- Peak-centered window + top-4 channels + feature MLP.

New combinations:
- peak-centered + channel dropout
- peak-centered + random shift
- peak-centered + real-noise superposition
- peak-centered + ADDC denoising + channel dropout
- peak-centered + top-6 channels
- peak-centered + all-12 channels
- peak-centered + class-weighted loss
- peak-centered + class-balanced sampler
- peak-centered + per-file maxabs normalization
- peak-centered + Inception 1D-CNN
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, WeightedRandomSampler

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    resize_signal,
    threshold_metrics,
    DEVICE,
    RANKED_CHANNELS,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    append_epoch,
    basic_features,
    binary_metrics,
    list_labeled,
    list_unlabeled,
    load_csv12,
    save_json,
    set_seed,
    tune_threshold,
)
from neural_net_test.scripts.run_addc_denoising_classification import ADDCNet1D, make_synthetic_noisy, train_denoiser, denoise_stack
from neural_net_test.scripts.run_advanced_binary_classification import InceptionNet1D

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EXPERIMENT_NAME = "14_combined_method_tests"
FOLDS = [1, 2, 3, 4]
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
FIXED_LENGTH = 512
PEAK_WINDOW_ROWS = 1000
TOP4 = TOP4_CHANNELS
TOP6 = RANKED_CHANNELS[:6]
ALL12 = list(range(12))
# =========================

STRATEGIES = [
    {"name": "peak_top4_mlp_baseline", "model": "mlp", "channels": TOP4, "norm": "train_zscore", "aug": "none", "balance": "none", "denoise": False},
    {"name": "peak_top4_mlp_channel_dropout", "model": "mlp", "channels": TOP4, "norm": "train_zscore", "aug": "channel_dropout", "balance": "none", "denoise": False},
    {"name": "peak_top4_mlp_random_shift", "model": "mlp", "channels": TOP4, "norm": "train_zscore", "aug": "random_shift", "balance": "none", "denoise": False},
    {"name": "peak_top4_mlp_real_noise_superpose", "model": "mlp", "channels": TOP4, "norm": "train_zscore", "aug": "real_noise_superpose", "balance": "none", "denoise": False},
    {"name": "peak_top4_mlp_addc_denoised_channel_dropout", "model": "mlp", "channels": TOP4, "norm": "train_zscore", "aug": "channel_dropout", "balance": "none", "denoise": True},
    {"name": "peak_top6_mlp", "model": "mlp", "channels": TOP6, "norm": "train_zscore", "aug": "none", "balance": "none", "denoise": False},
    {"name": "peak_all12_mlp", "model": "mlp", "channels": ALL12, "norm": "train_zscore", "aug": "none", "balance": "none", "denoise": False},
    {"name": "peak_top4_mlp_class_weighted_loss", "model": "mlp", "channels": TOP4, "norm": "train_zscore", "aug": "none", "balance": "weighted_loss", "denoise": False},
    {"name": "peak_top4_mlp_class_balanced_sampler", "model": "mlp", "channels": TOP4, "norm": "train_zscore", "aug": "none", "balance": "sampler", "denoise": False},
    {"name": "peak_top4_mlp_per_file_maxabs", "model": "mlp", "channels": TOP4, "norm": "per_file_maxabs", "aug": "none", "balance": "none", "denoise": False},
    {"name": "peak_top4_inception_raw", "model": "inception", "channels": TOP4, "norm": "train_zscore", "aug": "none", "balance": "none", "denoise": False},
]


class FeatureDataset(Dataset):
    def __init__(self, raw: np.ndarray, y: np.ndarray, aug: str, noise_bank: np.ndarray | None) -> None:
        self.raw = torch.tensor(raw, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.aug = aug
        self.noise_bank = None if noise_bank is None or len(noise_bank) == 0 else torch.tensor(noise_bank, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.raw.shape[0])

    def __getitem__(self, idx: int):
        return self.raw[idx], self.y[idx]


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


def peak_center_crop(x: np.ndarray, channels: list[int]) -> np.ndarray:
    score = np.abs(x[:, channels]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return resize_signal(x[start:end], FIXED_LENGTH)


def load_stack(paths: list[Path], channels: list[int]) -> np.ndarray:
    xs = []
    for p in paths:
        x = peak_center_crop(load_csv12(p), channels)
        xs.append(x[:, channels].T)
    return np.stack(xs).astype(np.float32)


def normalize_data(train: np.ndarray, val: np.ndarray, test: np.ndarray, noise: np.ndarray, method: str):
    if method == "train_zscore":
        mean = train.mean(axis=(0, 2), keepdims=True)
        std = np.where(train.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, train.std(axis=(0, 2), keepdims=True))
        scaler = {"method": method, "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}
        out = [((x - mean) / std).astype(np.float32) for x in [train, val, test, noise]]
        return (*out, scaler)
    if method == "per_file_maxabs":
        def f(x: np.ndarray) -> np.ndarray:
            if len(x) == 0:
                return x.astype(np.float32)
            scale = np.where(np.abs(x).max(axis=2, keepdims=True) < 1e-6, 1e-6, np.abs(x).max(axis=2, keepdims=True))
            return (x / scale).astype(np.float32)
        return f(train), f(val), f(test), f(noise), {"method": method}
    raise ValueError(method)


def channel_dropout(x: torch.Tensor, p: float = 0.50) -> torch.Tensor:
    y = x.clone()
    for i in range(y.shape[0]):
        if torch.rand(1, device=y.device).item() < p:
            ch = int(torch.randint(0, y.shape[1], (1,), device=y.device).item())
            y[i, ch, :] = 0.0
    return y


def random_shift(x: torch.Tensor, max_frac: float = 0.20) -> torch.Tensor:
    out = torch.zeros_like(x)
    max_shift = max(1, int(x.shape[-1] * max_frac))
    shifts = torch.randint(-max_shift, max_shift + 1, (x.shape[0],), device=x.device)
    for i, s in enumerate(shifts.tolist()):
        if s == 0:
            out[i] = x[i]
        elif s > 0:
            out[i, :, s:] = x[i, :, :-s]
        else:
            s = abs(s)
            out[i, :, :-s] = x[i, :, s:]
    return out


def real_noise_superpose(x: torch.Tensor, noise_bank: torch.Tensor | None) -> torch.Tensor:
    if noise_bank is None or len(noise_bank) == 0:
        return x
    idx = torch.randint(0, noise_bank.shape[0], (x.shape[0],), device=x.device)
    noise = noise_bank.to(x.device)[idx]
    noise = noise / noise.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    sig_std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    strength = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.05, 0.25)
    return x + strength * sig_std * noise


def apply_aug(x: torch.Tensor, aug: str, noise_bank: torch.Tensor | None) -> torch.Tensor:
    if aug == "none":
        return x
    if aug == "channel_dropout":
        return channel_dropout(x)
    if aug == "random_shift":
        return random_shift(x)
    if aug == "real_noise_superpose":
        return real_noise_superpose(x, noise_bank)
    raise ValueError(aug)


def fit_feature_scaler(train_raw: np.ndarray):
    feats = basic_features(train_raw)
    mean = feats.mean(axis=0, keepdims=True)
    std = np.where(feats.std(axis=0, keepdims=True) < 1e-6, 1e-6, feats.std(axis=0, keepdims=True))
    return mean.astype(np.float32), std.astype(np.float32)


def transform_features(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    feats = basic_features(raw)
    return ((feats - mean) / std).astype(np.float32)


def raw_loader(x: np.ndarray, y: np.ndarray, shuffle: bool, sampler=None):
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    if sampler is not None:
        return DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def make_sampler(y: np.ndarray):
    counts = np.bincount(y.astype(int), minlength=2)
    weights = np.asarray([1.0 / max(1, counts[int(v)]) for v in y], dtype=np.float32)
    return WeightedRandomSampler(torch.tensor(weights), num_samples=len(weights), replacement=True)


def train_mlp_on_raw(train_raw, y_train, val_raw, y_val, out_dir: Path, aug: str, noise_bank: np.ndarray | None, balance: str, pos_weight: float | None):
    feat_mean, feat_std = fit_feature_scaler(train_raw)
    model = MLP(basic_features(train_raw).shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    if pos_weight is None:
        loss_fn = nn.BCEWithLogitsLoss()
    else:
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=DEVICE))
    sampler = make_sampler(y_train) if balance == "sampler" else None
    train_loader = raw_loader(train_raw, y_train, sampler is None, sampler)
    val_x = transform_features(val_raw, feat_mean, feat_std)
    val_loader = raw_loader(val_x, y_val, False)
    noise_tensor = None if noise_bank is None or len(noise_bank) == 0 else torch.tensor(noise_bank, dtype=torch.float32, device=DEVICE)
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb_raw, yb in train_loader:
            xb_raw, yb = xb_raw.to(DEVICE), yb.to(DEVICE)
            xb_raw = apply_aug(xb_raw, aug, noise_tensor)
            xb = transform_features(xb_raw.detach().cpu().numpy(), feat_mean, feat_std)
            xb = torch.tensor(xb, dtype=torch.float32, device=DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses, val_probs, val_true = [], [], []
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
            "val_threshold": threshold,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save({"state_dict": model.state_dict(), "feat_mean": feat_mean, "feat_std": feat_std}, out_dir / "model.pt")
    return model, feat_mean, feat_std, best_val, best_epoch


def train_inception(train_raw, y_train, val_raw, y_val, out_dir: Path):
    model = InceptionNet1D(train_raw.shape[1], "gelu").to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val = float("inf")
    best_epoch = 0
    train_loader = raw_loader(train_raw, y_train, True)
    val_loader = raw_loader(val_raw, y_val, False)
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
        val_losses, val_probs, val_true = [], [], []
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
            "val_threshold": threshold,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "model.pt")
    return model, best_val, best_epoch


def predict_mlp(model, raw, y, feat_mean, feat_std):
    x = transform_features(raw, feat_mean, feat_std)
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in raw_loader(x, y, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def predict_raw_model(model, raw, y):
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in raw_loader(raw, y, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for strategy in STRATEGIES:
        for fold in FOLDS:
            train_paths, y_train = list_labeled(fold, "train")
            val_paths, y_val = list_labeled(fold, "val")
            test_paths, y_test = list_labeled(fold, "test")
            noise_paths = list_unlabeled(fold)

            channels = strategy["channels"]
            train_raw = load_stack(train_paths, channels)
            val_raw = load_stack(val_paths, channels)
            test_raw = load_stack(test_paths, channels)
            noise_raw = load_stack(noise_paths, channels) if noise_paths else np.zeros((0, len(channels), FIXED_LENGTH), dtype=np.float32)
            train_raw, val_raw, test_raw, noise_raw, scaler = normalize_data(train_raw, val_raw, test_raw, noise_raw, strategy["norm"])

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / EXPERIMENT_NAME / strategy["name"] / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)

                tr, va, te = train_raw, val_raw, test_raw
                denoiser_info = None
                if strategy["denoise"]:
                    den_train = np.concatenate([train_raw, noise_raw], axis=0) if len(noise_raw) else train_raw
                    split = max(1, int(0.8 * len(den_train)))
                    denoiser = train_denoiser(den_train[:split], den_train[split:] if split < len(den_train) else den_train[:1], out_dir / "addc_denoiser", seed)
                    tr = denoise_stack(denoiser, train_raw)
                    va = denoise_stack(denoiser, val_raw)
                    te = denoise_stack(denoiser, test_raw)
                    denoiser_info = "addc_style_synthetic_noise_denoiser"

                save_json(out_dir / "config.json", {
                    "experiment": EXPERIMENT_NAME,
                    "strategy": strategy,
                    "fold": fold,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "normalization": scaler,
                    "denoiser": denoiser_info,
                    "noise_files": [p.name for p in noise_paths],
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })

                pos_weight = None
                if strategy["balance"] == "weighted_loss":
                    counts = np.bincount(y_train.astype(int), minlength=2)
                    pos_weight = float(counts[0] / max(1, counts[1]))

                if strategy["model"] == "mlp":
                    model, feat_mean, feat_std, best_val, best_epoch = train_mlp_on_raw(
                        tr, y_train, va, y_val, out_dir, strategy["aug"], noise_raw, strategy["balance"], pos_weight
                    )
                    val_prob = predict_mlp(model, va, y_val, feat_mean, feat_std)
                    test_prob = predict_mlp(model, te, y_test, feat_mean, feat_std)
                elif strategy["model"] == "inception":
                    model, best_val, best_epoch = train_inception(tr, y_train, va, y_val, out_dir)
                    val_prob = predict_raw_model(model, va, y_val)
                    test_prob = predict_raw_model(model, te, y_test)
                else:
                    raise ValueError(strategy["model"])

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
                    "test_recall_tuned": metrics["test_tuned_threshold"]["recall"],
                    "test_specificity_tuned": metrics["test_tuned_threshold"]["specificity"],
                    "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"],
                    "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"],
                })

    save_json(OUT_ROOT / EXPERIMENT_NAME / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
