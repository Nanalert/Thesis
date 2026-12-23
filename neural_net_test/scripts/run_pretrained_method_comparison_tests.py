#!/usr/bin/env python3
"""Pretraining-method comparison tests.

Purpose:
- Keep the same classifier/input settings from the previous pretrained-transfer test.
- Change only the pretraining method.
- Use strict CV: pretraining uses train labeled + train_unlabeled only.

Methods tested:
- contrastive
- masked autoencoder
- denoising autoencoder
- channel-mask reconstruction
- multi-task pretraining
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

from neural_net_test.scripts.signal_pipeline import (
    FIXED_LENGTH, PEAK_WINDOW_ROWS, load_stack, normalize_pretraining as normalize, transform_signal,
)
from neural_net_test.scripts.common_nn import (
    SENSOR_3,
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
from neural_net_test.scripts.run_advanced_binary_classification import InceptionBlock1D

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EXPERIMENT_NAME = "27_pretrained_method_comparison_tests"
FOLDS = [1, 2, 3, 4]
BATCH_SIZE = 8
PRETRAIN_BATCH_SIZE = 16
PRETRAIN_EPOCHS = 80
FINETUNE_EPOCHS = 80
PATIENCE = 15
LR_PRETRAIN = 0.001
LR_FINETUNE = 0.001
TEMPERATURE = 0.2
# =========================

TOP4 = TOP4_CHANNELS

TESTS = [
    {
        "name": "pretrained_multiview_raw_derivative_energy_top4",
        "base_setting": "multiview_raw_derivative_energy_top4",
        "kind": "raw_derivative_energy",
        "channels": TOP4,
    },
    {
        "name": "pretrained_multiview_raw_derivative_top4",
        "base_setting": "multiview_raw_derivative_top4",
        "kind": "raw_derivative",
        "channels": TOP4,
    },
    {
        "name": "pretrained_derivative_peak_top4_remove_sensor3",
        "base_setting": "derivative_peak_top4_remove_sensor3",
        "kind": "derivative",
        "channels": [c for c in TOP4 if c not in SENSOR_3],
    },
    {
        "name": "pretrained_peak_top4_inception_raw",
        "base_setting": "peak_top4_inception_raw",
        "kind": "raw",
        "channels": TOP4,
    },
]

PRETRAIN_METHODS = [
    "contrastive",
    "masked_autoencoder",
    "denoising_autoencoder",
    "channel_mask_reconstruction",
    "multitask",
]


class Encoder1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, 32, 9, padding=4), nn.BatchNorm1d(32), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 5, padding=2), nn.BatchNorm1d(96), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder1D(nn.Module):
    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(96, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(64, 32, 7, padding=3), nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, out_channels, 9, padding=4),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class AutoEncoder1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = Encoder1D(channels)
        self.decoder = Decoder1D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ContrastiveModel(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = Encoder1D(channels)
        self.projector = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x).mean(dim=-1)
        return F.normalize(self.projector(feat), dim=1)


class MultiTaskModel(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = Encoder1D(channels)
        self.decoder = Decoder1D(channels)
        self.projector = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 32))

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def project(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x).mean(dim=-1)
        return F.normalize(self.projector(feat), dim=1)


class PretrainedInceptionClassifier(nn.Module):
    def __init__(self, encoder: Encoder1D) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            InceptionBlock1D(96, 96, "gelu"),
            InceptionBlock1D(96, 96, "gelu"),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(1)


def loader(x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool) -> DataLoader:
    xt = torch.tensor(x, dtype=torch.float32)
    if y is None:
        return DataLoader(TensorDataset(xt), batch_size=batch_size, shuffle=shuffle)
    return DataLoader(TensorDataset(xt, torch.tensor(y, dtype=torch.float32)), batch_size=batch_size, shuffle=shuffle)


def mask_time(x: torch.Tensor, frac: float = 0.15) -> torch.Tensor:
    y = x.clone()
    width = max(1, int(x.shape[-1] * frac))
    for i in range(y.shape[0]):
        start = int(torch.randint(0, y.shape[-1] - width + 1, (1,), device=x.device))
        y[i, :, start:start + width] = 0.0
    return y


def mask_channels(x: torch.Tensor, frac: float = 0.25) -> torch.Tensor:
    y = x.clone()
    n_mask = max(1, int(round(x.shape[1] * frac)))
    for i in range(y.shape[0]):
        idx = torch.randperm(x.shape[1], device=x.device)[:n_mask]
        y[i, idx, :] = 0.0
    return y


def add_noise(x: torch.Tensor, scale: float = 0.05) -> torch.Tensor:
    std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return x + scale * std * torch.randn_like(x)


def augment_view(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    max_shift = int(0.10 * y.shape[-1])
    shifts = torch.randint(-max_shift, max_shift + 1, (y.shape[0],), device=y.device)
    shifted = torch.zeros_like(y)
    for i, s in enumerate(shifts.tolist()):
        if s == 0:
            shifted[i] = y[i]
        elif s > 0:
            shifted[i, :, s:] = y[i, :, :-s]
        else:
            s = abs(s)
            shifted[i, :, :-s] = y[i, :, s:]
    y = shifted
    y = y * torch.empty(y.shape[0], 1, 1, device=y.device).uniform_(0.90, 1.10)
    y = add_noise(y, 0.02)
    if torch.rand(1, device=y.device).item() < 0.5:
        y = mask_time(y, 0.10)
    return y


def nt_xent(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.T) / TEMPERATURE
    sim = sim.masked_fill(torch.eye(2 * n, device=z.device).bool(), -1e9)
    labels = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, labels)


def pretrain_encoder(x_pre: np.ndarray, method: str, out_dir: Path) -> Encoder1D:
    dl = loader(x_pre, None, PRETRAIN_BATCH_SIZE, True)
    best = float("inf")
    bad = 0

    if method == "contrastive":
        model: nn.Module = ContrastiveModel(x_pre.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
        for epoch in range(1, PRETRAIN_EPOCHS + 1):
            model.train(); losses = []
            for (xb,) in dl:
                xb = xb.to(DEVICE)
                opt.zero_grad()
                loss = nt_xent(model(augment_view(xb)), model(augment_view(xb)))
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
                losses.append(float(loss.item()))
            mean_loss = float(np.mean(losses))
            append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "method": method, "loss": mean_loss})
            if mean_loss < best:
                best = mean_loss; bad = 0; torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
            else:
                bad += 1
                if bad >= PATIENCE: break
        enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
        enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
        return enc

    if method in {"masked_autoencoder", "denoising_autoencoder", "channel_mask_reconstruction"}:
        model = AutoEncoder1D(x_pre.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        for epoch in range(1, PRETRAIN_EPOCHS + 1):
            model.train(); losses = []
            for (xb,) in dl:
                xb = xb.to(DEVICE)
                if method == "masked_autoencoder":
                    inp = mask_time(xb, 0.15)
                elif method == "denoising_autoencoder":
                    inp = add_noise(xb, 0.08)
                else:
                    inp = mask_channels(xb, 0.25)
                opt.zero_grad()
                loss = loss_fn(model(inp), xb)
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
                losses.append(float(loss.item()))
            mean_loss = float(np.mean(losses))
            append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "method": method, "loss": mean_loss})
            if mean_loss < best:
                best = mean_loss; bad = 0; torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
            else:
                bad += 1
                if bad >= PATIENCE: break
        enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
        enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
        return enc

    if method == "multitask":
        model = MultiTaskModel(x_pre.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        for epoch in range(1, PRETRAIN_EPOCHS + 1):
            model.train(); losses = []
            for (xb,) in dl:
                xb = xb.to(DEVICE)
                opt.zero_grad()
                den_loss = loss_fn(model.reconstruct(add_noise(xb, 0.05)), xb)
                mask_loss = loss_fn(model.reconstruct(mask_time(mask_channels(xb, 0.20), 0.10)), xb)
                con_loss = nt_xent(model.project(augment_view(xb)), model.project(augment_view(xb)))
                loss = den_loss + mask_loss + 0.10 * con_loss
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
                losses.append(float(loss.item()))
            mean_loss = float(np.mean(losses))
            append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "method": method, "loss": mean_loss})
            if mean_loss < best:
                best = mean_loss; bad = 0; torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
            else:
                bad += 1
                if bad >= PATIENCE: break
        enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
        enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
        return enc

    raise ValueError(method)


def train_classifier(encoder: Encoder1D, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, out_dir: Path):
    model = PretrainedInceptionClassifier(encoder).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    train_dl = loader(x_train, y_train, BATCH_SIZE, True)
    val_dl = loader(x_val, y_val, BATCH_SIZE, False)
    best = float("inf"); best_epoch = 0; bad = 0
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train(); train_losses = []
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(xb), yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            train_losses.append(float(loss.item()))
        model.eval(); val_losses, probs, ys = [], [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                val_losses.append(float(loss_fn(logits, yb).item()))
                probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                ys.extend(yb.cpu().numpy().tolist())
        val_loss = float(np.mean(val_losses))
        threshold = tune_threshold(np.asarray(ys), np.asarray(probs))
        append_epoch(out_dir / "finetune_epoch_log.csv", {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_f1_fixed_0_5": binary_metrics(np.asarray(ys), np.asarray(probs), 0.5)["f1"],
            "val_f1_tuned": binary_metrics(np.asarray(ys), np.asarray(probs), threshold)["f1"],
            "val_threshold": threshold,
        })
        if val_loss < best:
            best = val_loss; best_epoch = epoch; bad = 0; torch.save(model.state_dict(), out_dir / "model.pt")
        else:
            bad += 1
            if bad >= PATIENCE: break
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    return model, best, best_epoch


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval(); probs = []
    with torch.no_grad():
        for xb, _ in loader(x, y, BATCH_SIZE, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def load_rows(path: Path) -> list[dict[str, object]]:
    return json.loads(path.read_text()) if path.exists() else []


def run_one(cfg: dict[str, object], method: str, fold: int, run_name: str, seed: int, out_dir: Path) -> dict[str, object]:
    train_paths, y_train = list_labeled(fold, "train")
    val_paths, y_val = list_labeled(fold, "val")
    test_paths, y_test = list_labeled(fold, "test")
    pre_paths = train_paths + list_unlabeled(fold)

    channels = list(cfg["channels"])
    kind = str(cfg["kind"])
    x_pre_raw = load_stack(pre_paths, channels, kind)
    x_train_raw = load_stack(train_paths, channels, kind)
    x_val_raw = load_stack(val_paths, channels, kind)
    x_test_raw = load_stack(test_paths, channels, kind)
    x_pre, x_train, x_val, x_test, scaler = normalize(x_pre_raw, x_train_raw, x_val_raw, x_test_raw)

    encoder = pretrain_encoder(x_pre, method, out_dir)
    model, best_val, best_epoch = train_classifier(encoder, x_train, y_train, x_val, y_val, out_dir)
    val_prob = predict(model, x_val, y_val)
    test_prob = predict(model, x_test, y_test)
    metrics = {
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        **threshold_metrics(y_val, val_prob, y_test, test_prob),
    }
    save_json(out_dir / "config.json", {
        "experiment": EXPERIMENT_NAME,
        "setting": cfg,
        "pretrain_method": method,
        "fold": fold,
        "run": run_name,
        "seed": seed,
        "strict_cv_note": "pretraining uses train labeled + train_unlabeled only",
        "kind": kind,
        "channels": channels,
        "normalization": scaler,
        "pretrain_files": [p.name for p in pre_paths],
        "train_files": [p.name for p in train_paths],
        "val_files": [p.name for p in val_paths],
        "test_files": [p.name for p in test_paths],
    })
    save_json(out_dir / "metrics.json", metrics)
    return metrics


def main() -> None:
    out_root = OUT_ROOT / EXPERIMENT_NAME
    summary_path = out_root / "summary.json"
    rows = load_rows(summary_path)
    done = {(r["setting"], r["pretrain_method"], int(r["fold"]), r["run"]) for r in rows}
    for cfg in TESTS:
        for method in PRETRAIN_METHODS:
            for fold in FOLDS:
                for run_name, seed in SEED_RUNS:
                    key = (cfg["name"], method, fold, run_name)
                    if key in done:
                        continue
                    out_dir = out_root / str(cfg["name"]) / method / f"fold_{fold:02d}" / run_name

                    set_seed(seed)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    metrics = run_one(cfg, method, fold, run_name, seed, out_dir)
                    fixed = metrics["test_fixed_0_5"]
                    tuned = metrics["test_tuned_threshold"]
                    row = {
                        "setting": cfg["name"],
                        "base_setting": cfg["base_setting"],
                        "kind": cfg["kind"],
                        "pretrain_method": method,
                        "fold": fold,
                        "run": run_name,
                        "seed": seed,
                        "best_epoch": metrics["best_epoch"],
                        "best_val_loss": metrics["best_val_loss"],
                        "fixed_f1": fixed["f1"],
                        "fixed_accuracy": fixed["accuracy"],
                        "fixed_balanced_accuracy": fixed["balanced_accuracy"],
                        "fixed_recall": fixed["recall"],
                        "fixed_specificity": fixed["specificity"],
                        "tuned_f1": tuned["f1"],
                        "tuned_accuracy": tuned["accuracy"],
                        "tuned_balanced_accuracy": tuned["balanced_accuracy"],
                        "tuned_recall": tuned["recall"],
                        "tuned_specificity": tuned["specificity"],
                        "tuned_threshold": tuned["threshold"],
                        "tuned_roc_auc": tuned["roc_auc"],
                        "tuned_pr_auc": tuned["pr_auc"],
                    }
                    rows.append(row)
                    done.add(key)
                    save_json(summary_path, rows)
                    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
