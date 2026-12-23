#!/usr/bin/env python3
"""Improved pretrained-model tests.

This tests the next useful pretraining improvements:
- peak-centered pretraining input
- Inception-style fine-tuning head
- masked autoencoder pretraining
- contrastive pretraining
- all-128 pretraining option
- longer autoencoder pretraining

Leakage note:
- strict modes use only fold train labeled + fold train_unlabeled files.
- all_128 modes use all fold files without labels and are marked non_strict.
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
    resize_signal,
    threshold_metrics,
    DEVICE,
    OUT_ROOT,
    SEED_RUNS,
    TOP4_CHANNELS,
    append_epoch,
    binary_metrics,
    list_all_split_files,
    list_labeled,
    list_unlabeled,
    load_csv12,
    save_json,
    set_seed,
    tune_threshold,
)

# =========================
# SETTINGS YOU CAN CHANGE
# =========================
EXPERIMENT_NAME = "16_improved_pretraining_tests"
FOLDS = [1, 2, 3, 4]
CHANNELS = TOP4_CHANNELS
FIXED_LENGTH = 512
PEAK_WINDOW_ROWS = 1000
BATCH_SIZE = 8
PRETRAIN_BATCH_SIZE = 16
FINETUNE_EPOCHS = 80
PRETRAIN_EPOCHS = 80
LONG_PRETRAIN_EPOCHS = 200
PRETRAIN_PATIENCE = 20
LR_PRETRAIN = 0.001
LR_FINETUNE = 0.001
TEMPERATURE = 0.2
# =========================

VARIANTS = [
    {"name": "full_ae_strict_inception_head", "task": "full_ae", "data_mode": "strict", "epochs": PRETRAIN_EPOCHS},
    {"name": "masked_ae_strict_inception_head", "task": "masked_ae", "data_mode": "strict", "epochs": PRETRAIN_EPOCHS},
    {"name": "full_ae_all128_inception_head", "task": "full_ae", "data_mode": "all_128", "epochs": PRETRAIN_EPOCHS},
    {"name": "masked_ae_all128_inception_head", "task": "masked_ae", "data_mode": "all_128", "epochs": PRETRAIN_EPOCHS},
    {"name": "contrastive_strict_inception_head", "task": "contrastive", "data_mode": "strict", "epochs": PRETRAIN_EPOCHS},
    {"name": "contrastive_all128_inception_head", "task": "contrastive", "data_mode": "all_128", "epochs": PRETRAIN_EPOCHS},
    {"name": "long_full_ae_strict_inception_head", "task": "full_ae", "data_mode": "strict", "epochs": LONG_PRETRAIN_EPOCHS},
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


class AutoEncoder1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = Encoder1D(channels)
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(96, 64, 5, padding=2), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(64, 32, 7, padding=3), nn.GELU(),
            nn.Conv1d(32, channels, 9, padding=4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class InceptionBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        branch = out_ch // 4
        self.b1 = nn.Conv1d(in_ch, branch, 3, padding=1)
        self.b2 = nn.Conv1d(in_ch, branch, 9, padding=4)
        self.b3 = nn.Conv1d(in_ch, branch, 21, padding=10)
        self.b4 = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, branch, 1))
        self.bn = nn.BatchNorm1d(branch * 4)
        self.skip = nn.Conv1d(in_ch, branch * 4, 1) if in_ch != branch * 4 else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.act(self.bn(y) + self.skip(x))


class PretrainedInceptionClassifier(nn.Module):
    def __init__(self, encoder: Encoder1D) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            InceptionBlock1D(96, 96),
            InceptionBlock1D(96, 96),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(1)


class ContrastiveModel(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = Encoder1D(channels)
        self.projector = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x).mean(dim=-1)
        z = self.projector(feat)
        return F.normalize(z, dim=1)


def peak_crop(x: np.ndarray) -> np.ndarray:
    score = np.abs(x[:, CHANNELS]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return resize_signal(x[start:end], FIXED_LENGTH)


def load_stack(paths: list[Path]) -> np.ndarray:
    xs = []
    for p in paths:
        x = peak_crop(load_csv12(p))
        xs.append(x[:, CHANNELS].T)
    return np.stack(xs).astype(np.float32)


def normalize(train: np.ndarray, *others: np.ndarray):
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = np.where(train.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, train.std(axis=(0, 2), keepdims=True))
    out = [((x - mean) / std).astype(np.float32) for x in (train, *others)]
    scaler = {"method": "train_zscore", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()}
    return (*out, scaler)


def loader(x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool) -> DataLoader:
    xt = torch.tensor(x, dtype=torch.float32)
    if y is None:
        return DataLoader(TensorDataset(xt), batch_size=batch_size, shuffle=shuffle)
    return DataLoader(TensorDataset(xt, torch.tensor(y, dtype=torch.float32)), batch_size=batch_size, shuffle=shuffle)


def mask_signal(x: torch.Tensor, frac: float = 0.25) -> torch.Tensor:
    y = x.clone()
    width = max(1, int(x.shape[-1] * frac))
    for i in range(y.shape[0]):
        start = int(torch.randint(0, y.shape[-1] - width + 1, (1,), device=x.device))
        y[i, :, start:start + width] = 0.0
    return y


def augment_view(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    # random shift
    max_shift = int(0.15 * y.shape[-1])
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
    # amplitude scale + small noise + optional mask
    y = y * torch.empty(y.shape[0], 1, 1, device=y.device).uniform_(0.85, 1.15)
    y = y + 0.03 * y.std(dim=(1, 2), keepdim=True).clamp_min(1e-6) * torch.randn_like(y)
    if torch.rand(1, device=y.device).item() < 0.5:
        y = mask_signal(y, 0.10)
    return y


def nt_xent(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.T) / TEMPERATURE
    mask = torch.eye(2 * n, device=z.device).bool()
    sim = sim.masked_fill(mask, -1e9)
    labels = torch.cat([torch.arange(n, 2*n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, labels)


def pretrain_autoencoder(x_pre: np.ndarray, variant: dict[str, object], out_dir: Path) -> Encoder1D:
    model = AutoEncoder1D(x_pre.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    dl = loader(x_pre, None, PRETRAIN_BATCH_SIZE, True)
    best = float("inf")
    bad = 0
    for epoch in range(1, int(variant["epochs"]) + 1):
        model.train()
        losses = []
        for (xb,) in dl:
            xb = xb.to(DEVICE)
            inp = mask_signal(xb) if variant["task"] == "masked_ae" else xb
            opt.zero_grad()
            loss = loss_fn(model(inp), xb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses))
        append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "loss": mean_loss})
        if mean_loss < best:
            best = mean_loss
            bad = 0
            torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
        else:
            bad += 1
            if bad >= PRETRAIN_PATIENCE:
                break
    enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
    enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
    return enc


def pretrain_contrastive(x_pre: np.ndarray, variant: dict[str, object], out_dir: Path) -> Encoder1D:
    model = ContrastiveModel(x_pre.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
    dl = loader(x_pre, None, PRETRAIN_BATCH_SIZE, True)
    best = float("inf")
    bad = 0
    for epoch in range(1, int(variant["epochs"]) + 1):
        model.train()
        losses = []
        for (xb,) in dl:
            xb = xb.to(DEVICE)
            x1 = augment_view(xb)
            x2 = augment_view(xb)
            opt.zero_grad()
            loss = nt_xent(model(x1), model(x2))
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses))
        append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "contrastive_loss": mean_loss})
        if mean_loss < best:
            best = mean_loss
            bad = 0
            torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
        else:
            bad += 1
            if bad >= PRETRAIN_PATIENCE:
                break
    enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
    enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
    return enc


def train_classifier(encoder_state: dict[str, torch.Tensor], x_train, y_train, x_val, y_val, out_dir: Path):
    enc = Encoder1D(x_train.shape[1]).to(DEVICE)
    enc.load_state_dict(encoder_state)
    model = PretrainedInceptionClassifier(enc).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    train_dl = loader(x_train, y_train, BATCH_SIZE, True)
    val_dl = loader(x_val, y_val, BATCH_SIZE, False)
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        losses = []
        for xb, yb in train_dl:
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
            "train_loss": float(np.mean(losses)),
            "val_loss": val_loss,
            "val_f1_tuned": binary_metrics(np.asarray(ys), np.asarray(probs), threshold)["f1"],
            "val_threshold": threshold,
        })
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "model.pt")
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location=DEVICE))
    return model, best, best_epoch


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader(x, y, BATCH_SIZE, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for variant in VARIANTS:
        for fold in FOLDS:
            train_paths, y_train = list_labeled(fold, "train")
            val_paths, y_val = list_labeled(fold, "val")
            test_paths, y_test = list_labeled(fold, "test")
            unlabeled_paths = list_unlabeled(fold)
            if variant["data_mode"] == "strict":
                pre_paths = train_paths + unlabeled_paths
                leakage_note = "strict: no validation/test files in pretraining"
            else:
                pre_paths = list_all_split_files(fold, include_test=True)
                leakage_note = "non_strict: all 128 fold files used without labels for pretraining"

            x_pre_raw = load_stack(pre_paths)
            x_train_raw = load_stack(train_paths)
            x_val_raw = load_stack(val_paths)
            x_test_raw = load_stack(test_paths)
            x_pre, x_train, x_val, x_test, scaler = normalize(x_pre_raw, x_train_raw, x_val_raw, x_test_raw)

            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / EXPERIMENT_NAME / variant["name"] / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": EXPERIMENT_NAME,
                    "variant": variant,
                    "fold": fold,
                    "seed": seed,
                    "channels": CHANNELS,
                    "crop": "peak_centered",
                    "fine_tune_head": "inception_style_head",
                    "leakage_note": leakage_note,
                    "normalization": scaler,
                    "pretrain_files": [p.name for p in pre_paths],
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })
                if variant["task"] == "contrastive":
                    encoder = pretrain_contrastive(x_pre, variant, out_dir)
                else:
                    encoder = pretrain_autoencoder(x_pre, variant, out_dir)
                encoder_state = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
                model, best_val, best_epoch = train_classifier(encoder_state, x_train, y_train, x_val, y_val, out_dir)
                val_prob = predict(model, x_val, y_val)
                test_prob = predict(model, x_test, y_test)
                metrics = {
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, val_prob, y_test, test_prob),
                }
                save_json(out_dir / "metrics.json", metrics)
                rows.append({
                    "variant": variant["name"],
                    "task": variant["task"],
                    "data_mode": variant["data_mode"],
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
