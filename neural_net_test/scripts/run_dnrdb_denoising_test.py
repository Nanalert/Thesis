#!/usr/bin/env python3
"""DnRDB-inspired denoising test for this dataset.

Important: this is inspired by the paper, not an exact reproduction.
The paper used clean high-SNR STEAD signals and real noise labels. Here we do not
have true clean targets, so we create noisy pairs from our train-fold signals.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import (
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    append_epoch,
    basic_features,
    binary_metrics,
    list_all_split_files,
    list_labeled,
    list_unlabeled,
    load_signal_stack,
    loader,
    normalize_by_train,
    normalize_train_val_test,
    save_json,
    set_seed,
    tune_threshold,
    threshold_metrics,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
FOLDS = [1, 2, 3, 4]
CHANNEL_SET = TOP4_CHANNELS
DENOISER_EPOCHS = 80
CLASSIFIER_EPOCHS = 80
BATCH_SIZE = 8
LR_DENOISER = 0.001
LR_CLASSIFIER = 0.001
STFT_N_FFT = 64
STFT_HOP = 16
NUM_RDB = 4  # paper used 8; 4 is safer for our tiny dataset/CPU.
GROWTH = 16
FEATURES = 32
# =========================


class RDB(nn.Module):
    def __init__(self, channels: int = FEATURES, growth: int = GROWTH, layers: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        in_ch = channels
        for _ in range(layers):
            self.layers.append(nn.Sequential(nn.Conv2d(in_ch, growth, 3, padding=1), nn.BatchNorm2d(growth), nn.ReLU()))
            in_ch += growth
        self.fuse = nn.Conv2d(in_ch, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for layer in self.layers:
            y = layer(torch.cat(feats, dim=1))
            feats.append(y)
        return x + self.fuse(torch.cat(feats, dim=1))


class DnRDBLite(nn.Module):
    """Small residual dense mask predictor for STFT magnitude."""

    def __init__(self, num_rdb: int = NUM_RDB) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(1, FEATURES, 3, padding=1), nn.ReLU(), nn.Conv2d(FEATURES, FEATURES, 3, padding=1), nn.ReLU())
        self.rdbs = nn.Sequential(*[RDB(FEATURES, GROWTH, 4) for _ in range(num_rdb)])
        self.out = nn.Sequential(nn.Conv2d(FEATURES, FEATURES, 3, padding=1), nn.ReLU(), nn.Conv2d(FEATURES, 1, 3, padding=1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.inp(x)
        f = self.rdbs(f)
        return self.out(f)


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


def flatten_channels(x: np.ndarray) -> np.ndarray:
    # x: files, channels, time -> samples, time
    return x.reshape(-1, x.shape[-1]).astype(np.float32)


def make_noisy(clean: torch.Tensor) -> torch.Tensor:
    noise = torch.randn_like(clean)
    strength = torch.empty(clean.shape[0], 1, device=clean.device).uniform_(0.05, 0.35)
    return clean + strength * clean.std(dim=1, keepdim=True).clamp_min(1e-6) * noise


def stft_mag_phase(wave: torch.Tensor):
    window = torch.hann_window(STFT_N_FFT, device=wave.device)
    spec = torch.stft(wave, n_fft=STFT_N_FFT, hop_length=STFT_HOP, window=window, return_complex=True)
    mag = spec.abs()
    phase = torch.angle(spec)
    return mag, phase


def istft_from_mag_phase(mag: torch.Tensor, phase: torch.Tensor, length: int) -> torch.Tensor:
    window = torch.hann_window(STFT_N_FFT, device=mag.device)
    spec = torch.polar(mag, phase)
    return torch.istft(spec, n_fft=STFT_N_FFT, hop_length=STFT_HOP, window=window, length=length)


def train_denoiser(train_waves: np.ndarray, val_waves: np.ndarray, out_dir: Path) -> DnRDBLite:
    model = DnRDBLite().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR_DENOISER)
    loss_fn = nn.MSELoss()
    train_tensor = torch.tensor(train_waves, dtype=torch.float32)
    val_tensor = torch.tensor(val_waves, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_tensor), batch_size=32, shuffle=False)
    best_val = float("inf")

    for epoch in range(1, DENOISER_EPOCHS + 1):
        model.train()
        train_losses = []
        for (clean,) in train_loader:
            clean = clean.to(DEVICE)
            noisy = make_noisy(clean)
            clean_mag, _ = stft_mag_phase(clean)
            noisy_mag, _ = stft_mag_phase(noisy)
            target_mask = (clean_mag / noisy_mag.clamp_min(1e-6)).clamp(0.0, 1.0).unsqueeze(1)
            inp = torch.log1p(noisy_mag).unsqueeze(1)
            opt.zero_grad()
            loss = loss_fn(model(inp), target_mask)
            loss.backward()
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for (clean,) in val_loader:
                clean = clean.to(DEVICE)
                noisy = make_noisy(clean)
                clean_mag, _ = stft_mag_phase(clean)
                noisy_mag, _ = stft_mag_phase(noisy)
                target_mask = (clean_mag / noisy_mag.clamp_min(1e-6)).clamp(0.0, 1.0).unsqueeze(1)
                inp = torch.log1p(noisy_mag).unsqueeze(1)
                val_losses.append(float(loss_fn(model(inp), target_mask).item()))
        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        append_epoch(out_dir / "denoiser_epoch_log.csv", {"epoch": epoch, "train_mask_mse": train_loss, "val_mask_mse": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out_dir / "denoiser_model.pt")

    model.load_state_dict(torch.load(out_dir / "denoiser_model.pt", map_location=DEVICE))
    return model


def denoise_stack(model: DnRDBLite, x: np.ndarray) -> np.ndarray:
    model.eval()
    files, channels, time_len = x.shape
    flat = flatten_channels(x)
    outs = []
    with torch.no_grad():
        for start in range(0, len(flat), 64):
            wave = torch.tensor(flat[start:start + 64], dtype=torch.float32, device=DEVICE)
            mag, phase = stft_mag_phase(wave)
            mask = model(torch.log1p(mag).unsqueeze(1)).squeeze(1)
            clean_mag = mag * mask
            clean = istft_from_mag_phase(clean_mag, phase, time_len)
            outs.append(clean.cpu().numpy())
    return np.concatenate(outs, axis=0).reshape(files, channels, time_len).astype(np.float32)


def make_feature_data(x_train: np.ndarray, x_val: np.ndarray, x_test: np.ndarray):
    f_train = basic_features(x_train)
    f_val = basic_features(x_val)
    f_test = basic_features(x_test)
    mean = f_train.mean(axis=0, keepdims=True)
    std = np.where(f_train.std(axis=0, keepdims=True) < 1e-6, 1e-6, f_train.std(axis=0, keepdims=True))
    return ((f_train - mean) / std).astype(np.float32), ((f_val - mean) / std).astype(np.float32), ((f_test - mean) / std).astype(np.float32)


def train_classifier(x_train, y_train, x_val, y_val, out_dir: Path):
    model = MLP(x_train.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR_CLASSIFIER, weight_decay=1e-4)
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
        set_seed(42)
        fold_dir = OUT_ROOT / "10_dnrdb_denoising_test" / f"fold_{fold:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_paths, y_train = list_labeled(fold, "train")
        val_paths, y_val = list_labeled(fold, "val")
        test_paths, y_test = list_labeled(fold, "test")
        x_train = load_signal_stack(train_paths, CHANNEL_SET)
        x_val = load_signal_stack(val_paths, CHANNEL_SET)
        x_test = load_signal_stack(test_paths, CHANNEL_SET)
        x_train, x_val, x_test, scaler = normalize_train_val_test(x_train, x_val, x_test)

        ssl_paths = train_paths + list_unlabeled(fold)
        x_ssl = load_signal_stack(ssl_paths, CHANNEL_SET)
        ssl_train = x_ssl[: max(1, int(len(x_ssl) * 0.8))]
        ssl_val = x_ssl[max(1, int(len(x_ssl) * 0.8)):]
        ssl_train, ssl_val, ssl_scaler = normalize_by_train(ssl_train, ssl_val)
        denoiser = train_denoiser(flatten_channels(ssl_train), flatten_channels(ssl_val), fold_dir)

        x_train_d = denoise_stack(denoiser, x_train)
        x_val_d = denoise_stack(denoiser, x_val)
        x_test_d = denoise_stack(denoiser, x_test)

        save_json(fold_dir / "config.json", {
            "experiment": "dnrdb_inspired_denoising_test",
            "note": "DnRDB-inspired residual dense STFT-mask denoiser; not exact paper reproduction.",
            "fold": fold,
            "channels": CHANNEL_SET,
            "denoiser_epochs": DENOISER_EPOCHS,
            "classifier_epochs": CLASSIFIER_EPOCHS,
            "num_rdb": NUM_RDB,
            "stft_n_fft": STFT_N_FFT,
            "stft_hop": STFT_HOP,
            "classification_scaler": scaler,
            "denoiser_scaler": ssl_scaler,
            "train_files": [p.name for p in train_paths],
            "val_files": [p.name for p in val_paths],
            "test_files": [p.name for p in test_paths],
            "denoiser_files": [p.name for p in ssl_paths],
        })

        for mode, a, b, c in [("raw", x_train, x_val, x_test), ("dnrdb_denoised", x_train_d, x_val_d, x_test_d)]:
            f_train, f_val, f_test = make_feature_data(a, b, c)
            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = fold_dir / mode / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                model, best_val, best_epoch = train_classifier(f_train, y_train, f_val, y_val, out_dir)
                val_prob = predict(model, f_val, y_val)
                test_prob = predict(model, f_test, y_test)
                metrics = {
                    "mode": mode,
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, val_prob, y_test, test_prob),
                }
                save_json(out_dir / "metrics.json", metrics)
                rows.append({
                    "mode": mode,
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                    "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"],
                    "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"],
                    "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"],
                    "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"],
                })

    save_json(OUT_ROOT / "10_dnrdb_denoising_test" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
