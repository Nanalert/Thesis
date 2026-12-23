#!/usr/bin/env python3
"""Pure seismic-paper augmentation test.

This tests augmentation methods inspired by Zhu, Mousavi, and Beroza
"Seismic Signal Augmentation to Improve Generalization of Deep Neural Networks".

Pure means:
- no peak-centered crop
- no mixed augmentations
- full resized signal only
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
    list_unlabeled,
    load_signal_stack,
    loader,
    normalize_train_val_test,
    save_json,
    set_seed,
    tune_threshold,
)
from neural_net_test.scripts.run_advanced_binary_classification import InceptionNet1D

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EPOCHS = 80
BATCH_SIZE = 8
LEARNING_RATE = 0.001
PATIENCE = 15
FOLDS = [1, 2, 3, 4]
CHANNEL_SET = TOP4_CHANNELS
MODEL_NAME = "inception_gelu_bce"
AUGMENTATIONS = [
    "no_aug",
    "random_shift",
    "real_noise_superpose",
    "channel_dropout",
    "resampling",
]
# =========================

AUGMENTATION_NOTES = {
    "no_aug": "Control baseline. No augmentation.",
    "random_shift": "Paper idea: random shift on the fly to reduce fixed-position bias.",
    "real_noise_superpose": "Paper idea: superpose noise. Here fold train_unlabeled files are used as proxy background/noise.",
    "channel_dropout": "Paper idea: randomly drop input channels to improve robustness to missing/weak sensors.",
    "resampling": "Paper idea: resampling. Here signal is slightly compressed/stretched then resized back.",
}


def random_shift(x: torch.Tensor, max_frac: float = 0.30) -> torch.Tensor:
    """Randomly shift waveform with zero padding.

    This is the closest safe version for our fixed-size file classifier.
    """
    b, c, t = x.shape
    out = torch.zeros_like(x)
    max_shift = max(1, int(t * max_frac))
    shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=x.device)
    for i, s in enumerate(shifts.tolist()):
        if s == 0:
            out[i] = x[i]
        elif s > 0:
            out[i, :, s:] = x[i, :, : t - s]
        else:
            s = abs(s)
            out[i, :, : t - s] = x[i, :, s:]
    return out


def channel_dropout(x: torch.Tensor, p: float = 0.50) -> torch.Tensor:
    y = x.clone()
    b, c, _ = y.shape
    for i in range(b):
        if torch.rand(1, device=x.device).item() < p:
            ch = int(torch.randint(0, c, (1,), device=x.device).item())
            y[i, ch, :] = 0.0
    return y


def resampling(x: torch.Tensor, min_scale: float = 0.85, max_scale: float = 1.15) -> torch.Tensor:
    b, c, t = x.shape
    outs = []
    for i in range(b):
        scale = float(torch.empty(1, device=x.device).uniform_(min_scale, max_scale).item())
        new_len = max(16, int(t * scale))
        y = F.interpolate(x[i : i + 1], size=new_len, mode="linear", align_corners=False)
        if new_len > t:
            start = (new_len - t) // 2
            y = y[:, :, start : start + t]
        elif new_len < t:
            left = (t - new_len) // 2
            right = t - new_len - left
            y = F.pad(y, (left, right))
        outs.append(y[0])
    return torch.stack(outs)


def real_noise_superpose(x: torch.Tensor, noise_bank: torch.Tensor | None, strength_min: float = 0.05, strength_max: float = 0.30) -> torch.Tensor:
    if noise_bank is None or noise_bank.shape[0] == 0:
        return x
    b = x.shape[0]
    idx = torch.randint(0, noise_bank.shape[0], (b,), device=x.device)
    noise = noise_bank[idx]
    # Normalize noise per sample, then scale relative to each signal amplitude.
    noise = noise / noise.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    sig_std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    strength = torch.empty(b, 1, 1, device=x.device).uniform_(strength_min, strength_max)
    return x + strength * sig_std * noise


def apply_aug(x: torch.Tensor, aug_name: str, noise_bank: torch.Tensor | None) -> torch.Tensor:
    if aug_name == "no_aug":
        return x
    if aug_name == "random_shift":
        return random_shift(x)
    if aug_name == "real_noise_superpose":
        return real_noise_superpose(x, noise_bank)
    if aug_name == "channel_dropout":
        return channel_dropout(x)
    if aug_name == "resampling":
        return resampling(x)
    raise ValueError(aug_name)


def train_one(model: nn.Module, train_loader, val_loader, out_dir: Path, aug_name: str, noise_bank: torch.Tensor | None) -> tuple[float, int]:
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            xb = apply_aug(xb, aug_name, noise_bank)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        val_probs = []
        val_true = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(float(loss_fn(logits, yb).item()))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_true.extend(yb.cpu().numpy().tolist())

        val_loss = float(np.mean(val_losses))
        val_prob = np.asarray(val_probs)
        val_true_arr = np.asarray(val_true)
        threshold = tune_threshold(val_true_arr, val_prob)
        append_epoch(out_dir / "epoch_log.csv", {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_f1_fixed_0_5": binary_metrics(val_true_arr, val_prob, 0.5)["f1"],
            "val_f1_tuned": binary_metrics(val_true_arr, val_prob, threshold)["f1"],
            "val_tuned_threshold": threshold,
            "learning_rate": opt.param_groups[0]["lr"],
        })

        scheduler.step(val_loss)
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
        for xb, _ in loader(x, y, BATCH_SIZE, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for aug_name in AUGMENTATIONS:
        for fold in FOLDS:
            train_paths, y_train = list_labeled(fold, "train")
            val_paths, y_val = list_labeled(fold, "val")
            test_paths, y_test = list_labeled(fold, "test")

            x_train = load_signal_stack(train_paths, CHANNEL_SET)
            x_val = load_signal_stack(val_paths, CHANNEL_SET)
            x_test = load_signal_stack(test_paths, CHANNEL_SET)
            x_train, x_val, x_test, scaler = normalize_train_val_test(x_train, x_val, x_test)

            # Noise bank is fitted with same scaler statistics indirectly by normalizing with training scaler.
            # It uses only train_unlabeled of the same fold, not validation/test files.
            noise_paths = list_unlabeled(fold)
            if noise_paths:
                x_noise = load_signal_stack(noise_paths, CHANNEL_SET)
                mean = np.asarray(scaler["mean"], dtype=np.float32).reshape(1, len(CHANNEL_SET), 1)
                std = np.asarray(scaler["std"], dtype=np.float32).reshape(1, len(CHANNEL_SET), 1)
                x_noise = ((x_noise - mean) / std).astype(np.float32)
            else:
                x_noise = np.zeros((0, len(CHANNEL_SET), x_train.shape[-1]), dtype=np.float32)

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / "09_seismic_paper_augmentation_pure" / aug_name / MODEL_NAME / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": "seismic_paper_augmentation_pure",
                    "architecture": MODEL_NAME,
                    "augmentation": aug_name,
                    "augmentation_note": AUGMENTATION_NOTES[aug_name],
                    "fold": fold,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "patience": PATIENCE,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "channels": CHANNEL_SET,
                    "crop": "full_signal_no_peak_centering",
                    "normalization": scaler,
                    "noise_bank_files": [p.name for p in noise_paths],
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })

                noise_bank = torch.tensor(x_noise, dtype=torch.float32, device=DEVICE)
                model = InceptionNet1D(x_train.shape[1], "gelu").to(DEVICE)
                best_val, best_epoch = train_one(model, loader(x_train, y_train, BATCH_SIZE), loader(x_val, y_val, BATCH_SIZE, False), out_dir, aug_name, noise_bank)

                model = InceptionNet1D(x_train.shape[1], "gelu").to(DEVICE)
                model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
                val_prob = predict(model, x_val, y_val)
                test_prob = predict(model, x_test, y_test)
                metrics = {
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, val_prob, y_test, test_prob),
                }
                save_json(out_dir / "metrics.json", metrics)
                rows.append({
                    "augmentation": aug_name,
                    "architecture": MODEL_NAME,
                    "fold": fold,
                    "run": run_name,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val,
                    "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                    "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"],
                    "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"],
                    "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"],
                    "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"],
                })

    save_json(OUT_ROOT / "09_seismic_paper_augmentation_pure" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
