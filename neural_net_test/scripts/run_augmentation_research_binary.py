#!/usr/bin/env python3
"""Research-based neural-network augmentation test.

Goal:
- Test signal augmentations from time-series/seismic-related literature.
- Keep the rest fixed: 4-fold CV, top-4 channels, z-score normalization, same seed rule.
- Use one raw-signal neural architecture so augmentation is the main variable.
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
CHANNEL_SET = TOP4_CHANNELS
FOLDS = [1, 2, 3, 4]
MODEL_NAME = "inception_gelu_bce"
ACTIVATION = "gelu"

AUGMENTATIONS = [
    "no_aug",
    "gaussian_noise",
    "colored_noise",
    "amplitude_scaling",
    "magnitude_warp",
    "time_shift_zero_pad",
    "window_slice_resize",
    "time_stretch_resize",
    "time_mask",
    "channel_dropout",
    "frequency_mask",
    "segment_permutation",
    "mixup",
    "polarity_flip",
]
# =========================


AUGMENTATION_NOTES = {
    "no_aug": "Control baseline. No augmentation.",
    "gaussian_noise": "Jittering/noise injection. Common in time-series augmentation surveys; tests sensor noise robustness.",
    "colored_noise": "Smoothed low-frequency noise. Closer to slow background vibration than pure white noise.",
    "amplitude_scaling": "Randomly changes signal strength. Tests if model depends too much on absolute amplitude.",
    "magnitude_warp": "Smooth amplitude curve over time. Time-series surveys test this as magnitude warping.",
    "time_shift_zero_pad": "Moves the waveform slightly earlier/later without wrapping. Useful if arrival time is not perfectly fixed.",
    "window_slice_resize": "Crops most of the signal and resizes back. Related to window slicing in time-series augmentation.",
    "time_stretch_resize": "Small speed/stretch change then resize back. Tests timing robustness.",
    "time_mask": "Hides a short time interval. Related to masking methods used in signal learning.",
    "channel_dropout": "Drops one channel sometimes. Tests sensor failure / weak sensor robustness.",
    "frequency_mask": "Removes a small random frequency band. Inspired by frequency masking in signal/audio augmentation.",
    "segment_permutation": "Cuts the signal into pieces and changes order. Tested in time-series surveys, but may be risky for seismic signals.",
    "mixup": "Mixes two training examples and labels. Pattern-mixing augmentation from time-series literature.",
    "polarity_flip": "Flips signal sign. Useful only if sensor polarity/sign direction should not change the class.",
}


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        pt = torch.where(target == 1, p, 1 - p)
        return (((1 - pt) ** self.gamma) * bce).mean()


def zero_pad_shift(x: torch.Tensor, max_frac: float = 0.08) -> torch.Tensor:
    out = torch.zeros_like(x)
    t = x.shape[-1]
    max_shift = max(1, int(t * max_frac))
    shifts = torch.randint(-max_shift, max_shift + 1, (x.shape[0],), device=x.device)
    for i, s in enumerate(shifts.tolist()):
        if s == 0:
            out[i] = x[i]
        elif s > 0:
            out[i, :, s:] = x[i, :, : t - s]
        else:
            s = abs(s)
            out[i, :, : t - s] = x[i, :, s:]
    return out


def random_crop_resize(x: torch.Tensor, min_frac: float = 0.80) -> torch.Tensor:
    b, c, t = x.shape
    outs = []
    for i in range(b):
        crop_len = int(t * float(torch.empty(1, device=x.device).uniform_(min_frac, 1.0).item()))
        start = int(torch.randint(0, t - crop_len + 1, (1,), device=x.device).item())
        crop = x[i : i + 1, :, start : start + crop_len]
        outs.append(F.interpolate(crop, size=t, mode="linear", align_corners=False)[0])
    return torch.stack(outs)


def time_stretch_resize(x: torch.Tensor, min_scale: float = 0.85, max_scale: float = 1.15) -> torch.Tensor:
    b, c, t = x.shape
    outs = []
    for i in range(b):
        scale = float(torch.empty(1, device=x.device).uniform_(min_scale, max_scale).item())
        new_len = max(8, int(t * scale))
        y = F.interpolate(x[i : i + 1], size=new_len, mode="linear", align_corners=False)
        if new_len > t:
            start = (new_len - t) // 2
            y = y[:, :, start : start + t]
        elif new_len < t:
            pad_left = (t - new_len) // 2
            pad_right = t - new_len - pad_left
            y = F.pad(y, (pad_left, pad_right))
        outs.append(y[0])
    return torch.stack(outs)


def magnitude_warp(x: torch.Tensor, sigma: float = 0.15, knots: int = 8) -> torch.Tensor:
    b, c, t = x.shape
    curve = 1.0 + sigma * torch.randn(b, c, knots, device=x.device)
    curve = F.interpolate(curve, size=t, mode="linear", align_corners=True)
    return x * curve


def time_mask(x: torch.Tensor, max_frac: float = 0.12) -> torch.Tensor:
    y = x.clone()
    b, c, t = y.shape
    max_len = max(1, int(t * max_frac))
    for i in range(b):
        length = int(torch.randint(1, max_len + 1, (1,), device=x.device).item())
        start = int(torch.randint(0, t - length + 1, (1,), device=x.device).item())
        y[i, :, start : start + length] = 0.0
    return y


def channel_dropout(x: torch.Tensor, p: float = 0.50) -> torch.Tensor:
    y = x.clone()
    b, c, _ = y.shape
    for i in range(b):
        if torch.rand(1, device=x.device).item() < p:
            ch = int(torch.randint(0, c, (1,), device=x.device).item())
            y[i, ch, :] = 0.0
    return y


def frequency_mask(x: torch.Tensor, max_frac: float = 0.08) -> torch.Tensor:
    spec = torch.fft.rfft(x, dim=-1)
    b, c, f = spec.shape
    max_width = max(1, int(f * max_frac))
    for i in range(b):
        width = int(torch.randint(1, max_width + 1, (1,), device=x.device).item())
        start = int(torch.randint(1, max(2, f - width), (1,), device=x.device).item())
        spec[i, :, start : start + width] = 0
    return torch.fft.irfft(spec, n=x.shape[-1], dim=-1).to(x.dtype)


def segment_permutation(x: torch.Tensor, segments: int = 4) -> torch.Tensor:
    b, c, t = x.shape
    pieces = torch.chunk(x, segments, dim=-1)
    outs = []
    for i in range(b):
        order = torch.randperm(len(pieces), device=x.device).tolist()
        outs.append(torch.cat([pieces[j][i] for j in order], dim=-1))
    return torch.stack(outs)


def colored_noise(x: torch.Tensor, strength: float = 0.03) -> torch.Tensor:
    noise = torch.randn_like(x)
    noise = F.avg_pool1d(noise, kernel_size=21, stride=1, padding=10)
    scale = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return x + strength * scale * noise


def apply_aug(x: torch.Tensor, y: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    if name == "no_aug":
        return x, y
    if name == "gaussian_noise":
        return x + 0.03 * x.std(dim=-1, keepdim=True).clamp_min(1e-6) * torch.randn_like(x), y
    if name == "colored_noise":
        return colored_noise(x), y
    if name == "amplitude_scaling":
        return x * torch.empty(x.shape[0], x.shape[1], 1, device=x.device).normal_(1.0, 0.12), y
    if name == "magnitude_warp":
        return magnitude_warp(x), y
    if name == "time_shift_zero_pad":
        return zero_pad_shift(x), y
    if name == "window_slice_resize":
        return random_crop_resize(x), y
    if name == "time_stretch_resize":
        return time_stretch_resize(x), y
    if name == "time_mask":
        return time_mask(x), y
    if name == "channel_dropout":
        return channel_dropout(x), y
    if name == "frequency_mask":
        return frequency_mask(x), y
    if name == "segment_permutation":
        return segment_permutation(x), y
    if name == "polarity_flip":
        sign = torch.where(torch.rand(x.shape[0], 1, 1, device=x.device) < 0.5, -1.0, 1.0)
        return x * sign, y
    if name == "mixup":
        if x.shape[0] < 2:
            return x, y
        lam = torch.distributions.Beta(0.4, 0.4).sample((x.shape[0],)).to(x.device)
        idx = torch.randperm(x.shape[0], device=x.device)
        x_mix = lam.view(-1, 1, 1) * x + (1 - lam).view(-1, 1, 1) * x[idx]
        y_mix = lam * y + (1 - lam) * y[idx]
        return x_mix, y_mix
    raise ValueError(name)


def train_one(model: nn.Module, train_loader, val_loader, aug_name: str, out_dir: Path) -> tuple[float, int]:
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
            xb, yb = apply_aug(xb, yb, aug_name)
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
        val_prob = np.asarray(val_probs)
        val_true = np.asarray(val_targets)
        tuned = tune_threshold(val_true, val_prob)
        append_epoch(out_dir / "epoch_log.csv", {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_f1_fixed_0_5": binary_metrics(val_true, val_prob, 0.5)["f1"],
            "val_f1_tuned": binary_metrics(val_true, val_prob, tuned)["f1"],
            "val_tuned_threshold": tuned,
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

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / "05_augmentation_research_binary" / aug_name / MODEL_NAME / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": "augmentation_research_binary",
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
                    "normalization": scaler,
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })

                model = InceptionNet1D(x_train.shape[1], ACTIVATION).to(DEVICE)
                best_val, best_epoch = train_one(model, loader(x_train, y_train, BATCH_SIZE), loader(x_val, y_val, BATCH_SIZE, False), aug_name, out_dir)

                model = InceptionNet1D(x_train.shape[1], ACTIVATION).to(DEVICE)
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
                    "test_f1_fixed_0_5": metrics["test_fixed_0_5"]["f1"],
                    "test_accuracy_fixed_0_5": metrics["test_fixed_0_5"]["accuracy"],
                    "test_f1_tuned": metrics["test_tuned_threshold"]["f1"],
                    "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"],
                    "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"],
                    "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"],
                    "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"],
                })

    save_json(OUT_ROOT / "05_augmentation_research_binary" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
