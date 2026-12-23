#!/usr/bin/env python3
"""Spectrogram CNN test inspired by seismic signal quality paper.

What this tests:
- Convert each CSV file into a 3-channel 64x64 spectrogram image.
- 3 image channels mean Sensor 1, Sensor 2, Sensor 3.
- Train VGG-style, ResNet-style, and Inception-style CNNs.
- Test safe spectrogram augmentations separately, not mixed.

Important difference from the paper:
- Their task was good/bad signal quality.
- Our task is mine absent / mine present.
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
    SENSOR_1,
    SENSOR_2,
    SENSOR_3,
    threshold_metrics,
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    append_epoch,
    binary_metrics,
    list_labeled,
    load_csv12,
    resize_signal,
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
PATIENCE = 15
FOLDS = [1, 2, 3, 4]
IMAGE_SIZE = 64
ARCHITECTURES = ["vgg_spectrogram", "resnet_spectrogram", "inception_spectrogram"]
AUGMENTATIONS = ["no_aug", "time_shift", "time_stretch", "time_mask"]
# =========================

AUGMENTATION_NOTES = {
    "no_aug": "Control baseline. No augmentation.",
    "time_shift": "Move spectrogram left/right. Tests if the model can handle signal arrival moving slightly.",
    "time_stretch": "Stretch/compress spectrogram time axis. Tests small speed/duration changes.",
    "time_mask": "Hide a small time band. Tests robustness when a short part is weak or missing.",
}


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def image_loader(x: np.ndarray, y: np.ndarray, shuffle: bool) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(ImageDataset(x, y), batch_size=BATCH_SIZE, shuffle=shuffle)


def sensor_waveforms(path: Path) -> np.ndarray:
    """Return 3 sensor waveforms from 12 raw channels.

    Each sensor has 4 axes. RMS keeps signal strength without choosing one axis.
    """
    x = resize_signal(load_csv12(path), length=512)  # rows x 12 channels
    sensors = []
    for axes in (SENSOR_1, SENSOR_2, SENSOR_3):
        group = x[:, axes]
        sensors.append(np.sqrt(np.mean(group * group, axis=1)))
    return np.stack(sensors).astype(np.float32)  # 3 x time


def fit_wave_scaler(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    waves = np.stack([sensor_waveforms(p) for p in paths])
    mean = waves.mean(axis=(0, 2), keepdims=True)
    std = np.where(waves.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, waves.std(axis=(0, 2), keepdims=True))
    return mean.astype(np.float32), std.astype(np.float32)


def wave_to_spectrogram(wave: np.ndarray) -> np.ndarray:
    """Convert 3 x time waveform into 3 x 64 x 64 log spectrogram."""
    imgs = []
    for c in range(wave.shape[0]):
        sig = torch.tensor(wave[c], dtype=torch.float32)
        spec = torch.stft(
            sig,
            n_fft=128,
            hop_length=8,
            win_length=128,
            window=torch.hann_window(128),
            return_complex=True,
            center=True,
        ).abs()
        spec = torch.log1p(spec)
        spec = spec[:IMAGE_SIZE, :IMAGE_SIZE]
        if spec.shape[0] < IMAGE_SIZE or spec.shape[1] < IMAGE_SIZE:
            spec = F.pad(spec, (0, IMAGE_SIZE - spec.shape[1], 0, IMAGE_SIZE - spec.shape[0]))
        imgs.append(spec.numpy())
    return np.stack(imgs).astype(np.float32)


def load_spectrogram_stack(paths: list[Path], mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    xs = []
    for p in paths:
        wave = sensor_waveforms(p)
        wave = ((wave[None, :, :] - mean) / std)[0]
        xs.append(wave_to_spectrogram(wave))
    return np.stack(xs).astype(np.float32)


def normalize_images(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, list[float]]]:
    mean = train.mean(axis=(0, 2, 3), keepdims=True)
    std = np.where(train.std(axis=(0, 2, 3), keepdims=True) < 1e-6, 1e-6, train.std(axis=(0, 2, 3), keepdims=True))
    scaler = {
        "method": "spectrogram_image_zscore_per_sensor_channel",
        "mean": mean.reshape(-1).tolist(),
        "std": std.reshape(-1).tolist(),
    }
    return ((train - mean) / std).astype(np.float32), ((val - mean) / std).astype(np.float32), ((test - mean) / std).astype(np.float32), scaler


def apply_aug(x: torch.Tensor, name: str) -> torch.Tensor:
    """Apply one spectrogram augmentation to training batch only."""
    if name == "no_aug":
        return x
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
    if name == "time_mask":
        y = x.clone()
        width = 8
        for i in range(y.shape[0]):
            start = int(torch.randint(0, y.shape[-1] - width + 1, (1,), device=x.device).item())
            y[i, :, :, start : start + width] = 0.0
        return y
    raise ValueError(name)


def act() -> nn.Module:
    return nn.GELU()


class VGGSpecCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), act(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), act(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), act(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), act(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), act(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Dropout(0.30), nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool: bool = True) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), act(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()
        self.activation = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.activation(self.body(x) + self.skip(x)))


class ResNetSpecCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            ResBlock2D(3, 32),
            ResBlock2D(32, 64),
            ResBlock2D(64, 128, pool=False),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.30), nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class InceptionBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        branch = out_ch // 4
        self.b1 = nn.Conv2d(in_ch, branch, 1)
        self.b2 = nn.Conv2d(in_ch, branch, 3, padding=1)
        self.b3 = nn.Conv2d(in_ch, branch, 5, padding=2)
        self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), nn.Conv2d(in_ch, branch, 1))
        self.bn = nn.BatchNorm2d(branch * 4)
        self.skip = nn.Conv2d(in_ch, branch * 4, 1) if in_ch != branch * 4 else nn.Identity()
        self.activation = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.activation(self.bn(y) + self.skip(x))


class InceptionSpecCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            InceptionBlock2D(3, 64), nn.MaxPool2d(2),
            InceptionBlock2D(64, 64), nn.MaxPool2d(2),
            InceptionBlock2D(64, 128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.30), nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def make_model(name: str) -> nn.Module:
    if name == "vgg_spectrogram":
        return VGGSpecCNN().to(DEVICE)
    if name == "resnet_spectrogram":
        return ResNetSpecCNN().to(DEVICE)
    if name == "inception_spectrogram":
        return InceptionSpecCNN().to(DEVICE)
    raise ValueError(name)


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


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in image_loader(x, y, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for arch in ARCHITECTURES:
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
                    out_dir = OUT_ROOT / "11_spectrogram_cnn_test" / aug_name / arch / f"fold_{fold:02d}" / run_name
                    out_dir.mkdir(parents=True, exist_ok=True)
                    save_json(out_dir / "config.json", {
                        "experiment": "spectrogram_cnn_test",
                        "paper_reference": "CNN for seismic signal quality assessment using 64x64 spectrogram images",
                        "architecture": arch,
                        "augmentation": aug_name,
                        "augmentation_note": AUGMENTATION_NOTES[aug_name],
                        "fold": fold,
                        "seed": seed,
                        "epochs": EPOCHS,
                        "patience": PATIENCE,
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "image_size": IMAGE_SIZE,
                        "input": "3-channel image: sensor_1_spectrogram, sensor_2_spectrogram, sensor_3_spectrogram",
                        "wave_scaler": {"method": "zscore_per_sensor_waveform", "mean": wave_mean.reshape(-1).tolist(), "std": wave_std.reshape(-1).tolist()},
                        "image_scaler": image_scaler,
                        "train_files": [p.name for p in train_paths],
                        "val_files": [p.name for p in val_paths],
                        "test_files": [p.name for p in test_paths],
                    })

                    model = make_model(arch)
                    best_val, best_epoch = train_one(model, image_loader(x_train, y_train, True), image_loader(x_val, y_val, False), out_dir, aug_name)

                    model = make_model(arch)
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
                        "architecture": arch,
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

    save_json(OUT_ROOT / "11_spectrogram_cnn_test" / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))


if __name__ == "__main__":
    main()
