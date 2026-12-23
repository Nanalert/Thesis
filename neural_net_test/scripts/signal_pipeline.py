"""Shared peak preprocessing and supervised training for experiments 24-28."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common_nn import (
    DEVICE, FIXED_LENGTH, append_epoch, binary_metrics, load_csv12,
    normalize_train_val_test, resize_signal, tune_threshold,
)

PEAK_WINDOW_ROWS = 1000
EPOCHS = 60
PATIENCE = 12
BATCH_SIZE = 8
LEARNING_RATE = 0.001


def peak_crop(x: np.ndarray, channels: list[int]) -> np.ndarray:
    score = np.abs(x[:, channels]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return x[start:end]


def rolling_energy(x: np.ndarray, win: int = 31) -> np.ndarray:
    kernel = np.ones(win, dtype=np.float32) / float(win)
    out = np.zeros_like(x, dtype=np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.sqrt(np.convolve(x[:, c] * x[:, c], kernel, mode="same"))
    return out


def transform_signal(x: np.ndarray, channels: list[int], kind: str) -> np.ndarray:
    return views_from_crop(peak_crop(x, channels), channels, kind, FIXED_LENGTH)


def views_from_crop(crop, channels, kind, length):
    """Reuse the same event for different axes and input lengths."""
    z = crop[:, channels]
    if length != len(crop):
        z = resize_signal(z, length)
    derivative = np.diff(z, axis=0, prepend=z[:1]).astype(np.float32)
    if kind == "raw":
        out = z
    elif kind == "derivative":
        out = derivative
    elif kind == "raw_derivative":
        out = np.concatenate([z, derivative], axis=1)
    elif kind == "raw_derivative_energy":
        out = np.concatenate([z, derivative, rolling_energy(z)], axis=1)
    else:
        raise ValueError(kind)
    return out.T.astype(np.float32)


def load_stack(paths: list[Path], channels: list[int], kind: str) -> np.ndarray:
    return np.stack([transform_signal(load_csv12(p), channels, kind) for p in paths]).astype(np.float32)


def apply_scaler(x, scaler):
    """Apply training statistics without refitting on the held-out files."""
    mean = np.asarray(scaler["mean"], dtype=np.float32)[None, :, None]
    std = np.asarray(scaler["std"], dtype=np.float32)[None, :, None]
    return (x - mean) / std


def normalize_pretraining(pre: np.ndarray, train: np.ndarray, val: np.ndarray, test: np.ndarray):
    fit = np.concatenate([pre, train], axis=0)
    mean = fit.mean(axis=(0, 2), keepdims=True)
    std = fit.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1e-6, std)
    scaler = {"method": "zscore_from_pretrain_plus_train_only", "mean": mean.ravel().tolist(), "std": std.ravel().tolist()}
    return tuple(((x - mean) / std).astype(np.float32) for x in (pre, train, val, test)) + (scaler,)


def normalize(train, val, test):
    if train.ndim == 3:
        return normalize_train_val_test(train, val, test)
    # The 2D transform is a single image per file.
    mean, std = float(train.mean()), max(float(train.std()), 1e-6)
    scaler = {"method": "zscore_image_from_train_only", "mean": mean, "std": std}
    return tuple(((x - mean) / std).astype(np.float32) for x in (train, val, test)) + (scaler,)


def make_loader(x: np.ndarray, y: np.ndarray, shuffle: bool, batch_size=BATCH_SIZE) -> DataLoader:
    return DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)), batch_size=batch_size, shuffle=shuffle)


class EarlyStop:
    def __init__(self, patience, min_epochs=1, min_delta=0.0):
        self.patience, self.min_epochs, self.min_delta = patience, min_epochs, min_delta
        self.reference = float("inf")
        self.last_improvement = 0

    def stop(self, epoch, loss):
        if loss < self.reference - self.min_delta:
            self.reference = loss
            self.last_improvement = epoch
        return epoch >= self.min_epochs and epoch - self.last_improvement >= self.patience


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                out_dir: Path, *, epochs=EPOCHS, patience=PATIENCE, min_epochs=1,
                min_delta=0.0, learning_rate=LEARNING_RATE) -> tuple[float, int]:
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_val = float("inf")
    best_epoch = 0
    early_stop = EarlyStop(patience, min_epochs, min_delta)
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            train_losses.append(loss.item() * len(yb))

        model.eval()
        val_losses, val_probs, val_true = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(loss_fn(logits, yb).item() * len(yb))
                val_probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                val_true.extend(yb.cpu().numpy().tolist())
        val_loss = sum(val_losses) / len(val_true)
        threshold = tune_threshold(np.asarray(val_true), np.asarray(val_probs))
        append_epoch(out_dir / "epoch_log.csv", {
            "epoch": epoch,
            "train_loss": sum(train_losses) / len(train_loader.dataset),
            "val_loss": val_loss,
            "val_f1_fixed_0_5": binary_metrics(np.asarray(val_true), np.asarray(val_probs), 0.5)["f1"],
            "val_f1_tuned": binary_metrics(np.asarray(val_true), np.asarray(val_probs), threshold)["f1"],
            "val_threshold": threshold,
        })
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "model.pt")
        if early_stop.stop(epoch, val_loss):
            break
    return best_val, best_epoch


def predict_probs(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in make_loader(x, y, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def aggregate_file_probs(window_probs: np.ndarray, file_ids: list[int], n_files: int) -> np.ndarray:
    ids = np.asarray(file_ids)
    out = []
    for file_id in range(n_files):
        p = window_probs[ids == file_id]
        out.append(float(0.5 * p.mean() + 0.5 * p.max()))
    return np.asarray(out, dtype=np.float32)
