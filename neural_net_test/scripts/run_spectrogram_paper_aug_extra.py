#!/usr/bin/env python3
"""Extra spectrogram augmentation tests from seismic augment_2 paper.

Purpose:
- First test the missing single augmentations:
  horizontal flip, vertical flip, rotation, Gaussian noise, frequency mask.
- Then test every pairwise augmentation combination from the paper list.

Why pairwise combinations:
- The paper says combination augmentation.
- Full mathematical combinations of 8 methods = 255 sets.
- With 4 folds and 10 seed-runs that would be 10,200 training runs.
- Pairwise tests every direct two-method combination while staying possible to run.
"""

from __future__ import annotations

import itertools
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

from neural_net_test.scripts.common_nn import threshold_metrics, DEVICE, OUT_ROOT, SEED_RUNS, append_epoch, binary_metrics, list_labeled, save_json, set_seed, tune_threshold
from neural_net_test.scripts.run_spectrogram_cnn_test import (
    AUGMENTATION_NOTES,
    BATCH_SIZE,
    EPOCHS,
    FOLDS,
    IMAGE_SIZE,
    LEARNING_RATE,
    PATIENCE,
    InceptionSpecCNN,
    fit_wave_scaler,
    image_loader,
    load_spectrogram_stack,
    normalize_images,
    predict,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
ARCHITECTURE = "inception_spectrogram"
EXPERIMENT_NAME = "12_spectrogram_paper_aug_extra"
PAPER_AUGS = [
    "time_shift",
    "time_stretch",
    "horizontal_flip",
    "vertical_flip",
    "rotation",
    "gaussian_noise",
    "time_mask",
    "frequency_mask",
]
SINGLE_AUGS = PAPER_AUGS
PAIRWISE_COMBOS = ["+".join(pair) for pair in itertools.combinations(PAPER_AUGS, 2)]
AUGMENTATIONS = SINGLE_AUGS + PAIRWISE_COMBOS
# =========================

EXTRA_NOTES = {
    **AUGMENTATION_NOTES,
    "horizontal_flip": "Flip spectrogram left-right. This is like reversing time order in the spectrogram.",
    "vertical_flip": "Flip spectrogram up-down. This reverses low/high frequency position.",
    "rotation": "Rotate spectrogram image. This is image-style augmentation and may not preserve signal meaning.",
    "gaussian_noise": "Add random noise to the spectrogram image.",
    "frequency_mask": "Hide a frequency band in the spectrogram image.",
}


def one_aug(x: torch.Tensor, name: str) -> torch.Tensor:
    """Apply one augmentation method to a batch."""
    if name == "time_shift":
        out = torch.zeros_like(x)
        max_shift = 8
        shifts = torch.randint(-max_shift, max_shift + 1, (x.shape[0],), device=x.device)
        for i, s in enumerate(shifts.tolist()):
            if s == 0:
                out[i] = x[i]
            elif s > 0:
                out[i, :, :, s:] = x[i, :, :, : -s]
            else:
                s = abs(s)
                out[i, :, :, : -s] = x[i, :, :, s:]
        return out
    if name == "time_stretch":
        outs = []
        for i in range(x.shape[0]):
            scale = float(torch.empty(1, device=x.device).uniform_(0.85, 1.15).item())
            new_w = max(16, int(x.shape[-1] * scale))
            y = F.interpolate(x[i : i + 1], size=(x.shape[-2], new_w), mode="bilinear", align_corners=False)
            if new_w > x.shape[-1]:
                start = (new_w - x.shape[-1]) // 2
                y = y[:, :, :, start : start + x.shape[-1]]
            elif new_w < x.shape[-1]:
                left = (x.shape[-1] - new_w) // 2
                right = x.shape[-1] - new_w - left
                y = F.pad(y, (left, right, 0, 0))
            outs.append(y[0])
        return torch.stack(outs)
    if name == "horizontal_flip":
        return torch.flip(x, dims=[-1])
    if name == "vertical_flip":
        return torch.flip(x, dims=[-2])
    if name == "rotation":
        # Small random rotation. Output size stays 64x64.
        b = x.shape[0]
        angles = torch.empty(b, device=x.device).uniform_(-10.0, 10.0) * torch.pi / 180.0
        theta = torch.zeros(b, 2, 3, device=x.device)
        theta[:, 0, 0] = torch.cos(angles)
        theta[:, 0, 1] = -torch.sin(angles)
        theta[:, 1, 0] = torch.sin(angles)
        theta[:, 1, 1] = torch.cos(angles)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if name == "gaussian_noise":
        sigma = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.03, 0.10)
        return x + sigma * torch.randn_like(x)
    if name == "time_mask":
        y = x.clone()
        width = 8
        for i in range(y.shape[0]):
            start = int(torch.randint(0, y.shape[-1] - width + 1, (1,), device=x.device).item())
            y[i, :, :, start : start + width] = 0.0
        return y
    if name == "frequency_mask":
        y = x.clone()
        width = 8
        for i in range(y.shape[0]):
            start = int(torch.randint(0, y.shape[-2] - width + 1, (1,), device=x.device).item())
            y[i, :, start : start + width, :] = 0.0
        return y
    raise ValueError(name)


def apply_aug(x: torch.Tensor, aug_name: str) -> torch.Tensor:
    """Apply one augmentation or a pair written as aug1+aug2."""
    y = x
    for part in aug_name.split("+"):
        y = one_aug(y, part)
    return y


def train_one(model: nn.Module, train_loader, val_loader, out_dir: Path, aug_name: str) -> tuple[float, int]:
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
            xb = apply_aug(xb, aug_name)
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


def main() -> None:
    rows = []
    for aug_name in AUGMENTATIONS:
        for fold in FOLDS:
            train_paths, y_train = list_labeled(fold, "train")
            val_paths, y_val = list_labeled(fold, "val")
            test_paths, y_test = list_labeled(fold, "test")

            wave_mean, wave_std = fit_wave_scaler(train_paths)
            x_train = load_spectrogram_stack(train_paths, wave_mean, wave_std)
            x_val = load_spectrogram_stack(val_paths, wave_mean, wave_std)
            x_test = load_spectrogram_stack(test_paths, wave_mean, wave_std)
            x_train, x_val, x_test, image_scaler = normalize_images(x_train, x_val, x_test)

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                safe_aug_name = aug_name.replace("+", "__plus__")
                out_dir = OUT_ROOT / EXPERIMENT_NAME / safe_aug_name / ARCHITECTURE / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": EXPERIMENT_NAME,
                    "architecture": ARCHITECTURE,
                    "augmentation": aug_name,
                    "augmentation_parts": aug_name.split("+"),
                    "augmentation_notes": {p: EXTRA_NOTES[p] for p in aug_name.split("+")},
                    "fold": fold,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "patience": PATIENCE,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "image_size": IMAGE_SIZE,
                    "input": "3-channel 64x64 spectrogram image from 3 sensors",
                    "image_scaler": image_scaler,
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })

                model = InceptionSpecCNN().to(DEVICE)
                best_val, best_epoch = train_one(model, image_loader(x_train, y_train, True), image_loader(x_val, y_val, False), out_dir, aug_name)

                model = InceptionSpecCNN().to(DEVICE)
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
                    "architecture": ARCHITECTURE,
                    "augmentation": aug_name,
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
