#!/usr/bin/env python3
"""Train-with-pretrained experiment.

Goal:
- Test top architecture-style settings with a pretrained encoder.
- Test top augmentation-style settings with the same pretrained encoder.

Pretraining rule:
- Uses fold train labeled files + fold train_unlabeled files only.
- Does not use validation/test files for pretraining.
- Pretraining task is autoencoder reconstruction.

Fine-tuning rule:
- Binary classifier uses labeled train files only.
- Validation is used for threshold tuning/model selection.
- Test split is used only for final fold metric.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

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
EXPERIMENT_NAME = "15_train_with_pretrained"
FOLDS = [1, 2, 3, 4]
CHANNELS = TOP4_CHANNELS
FIXED_LENGTH = 512
PEAK_WINDOW_ROWS = 1000
PRETRAIN_EPOCHS = 60
FINETUNE_EPOCHS = 80
BATCH_SIZE = 8
PRETRAIN_BATCH_SIZE = 16
LR_PRETRAIN = 0.001
LR_FINETUNE = 0.001
# =========================

ARCHITECTURE_TESTS = [
    {"name": "arch_01_linear_head", "pool": "avg", "head": "linear", "dropout": 0.20, "freeze": False},
    {"name": "arch_02_mlp_head", "pool": "avg", "head": "mlp", "dropout": 0.20, "freeze": False},
    {"name": "arch_03_deep_mlp_head", "pool": "avg", "head": "deep", "dropout": 0.20, "freeze": False},
    {"name": "arch_04_attention_pool", "pool": "attention", "head": "mlp", "dropout": 0.20, "freeze": False},
    {"name": "arch_05_max_pool", "pool": "max", "head": "mlp", "dropout": 0.20, "freeze": False},
    {"name": "arch_06_avg_max_pool", "pool": "avgmax", "head": "mlp", "dropout": 0.20, "freeze": False},
    {"name": "arch_07_high_dropout", "pool": "avg", "head": "mlp", "dropout": 0.40, "freeze": False},
    {"name": "arch_08_low_dropout", "pool": "avg", "head": "mlp", "dropout": 0.10, "freeze": False},
    {"name": "arch_09_frozen_encoder", "pool": "avg", "head": "mlp", "dropout": 0.20, "freeze": True},
    {"name": "arch_10_residual_head", "pool": "avg", "head": "residual", "dropout": 0.20, "freeze": False},
]

AUGMENTATION_TESTS = [
    {"name": "aug_01_no_aug", "aug": "none"},
    {"name": "aug_02_random_shift", "aug": "random_shift"},
    {"name": "aug_03_channel_dropout", "aug": "channel_dropout"},
    {"name": "aug_04_real_noise_superpose", "aug": "real_noise_superpose"},
    {"name": "aug_05_gaussian_noise", "aug": "gaussian_noise"},
    {"name": "aug_06_colored_noise", "aug": "colored_noise"},
    {"name": "aug_07_amplitude_scaling", "aug": "amplitude_scaling"},
    {"name": "aug_08_time_mask", "aug": "time_mask"},
    {"name": "aug_09_time_stretch", "aug": "time_stretch"},
    {"name": "aug_10_polarity_flip", "aug": "polarity_flip"},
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


class PretrainedClassifier(nn.Module):
    def __init__(self, encoder: Encoder1D, cfg: dict[str, object]) -> None:
        super().__init__()
        self.encoder = encoder
        self.pool = str(cfg["pool"])
        self.freeze = bool(cfg["freeze"])
        if self.freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
        in_dim = 192 if self.pool == "avgmax" else 96
        drop = float(cfg["dropout"])
        head = str(cfg["head"])
        if self.pool == "attention":
            self.attn = nn.Sequential(nn.Conv1d(96, 32, 1), nn.GELU(), nn.Conv1d(32, 1, 1), nn.Softmax(dim=-1))
        else:
            self.attn = None
        if head == "linear":
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(in_dim, 1))
        elif head == "mlp":
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(in_dim, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 1))
        elif head == "deep":
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(in_dim, 96), nn.GELU(), nn.Dropout(drop), nn.Linear(96, 32), nn.GELU(), nn.Linear(32, 1))
        elif head == "residual":
            self.proj = nn.Linear(in_dim, 64)
            self.block = nn.Sequential(nn.GELU(), nn.Dropout(drop), nn.Linear(64, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 64))
            self.out = nn.Linear(64, 1)
            self.head = None
        else:
            raise ValueError(head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        if self.pool == "avg":
            pooled = feat.mean(dim=-1)
        elif self.pool == "max":
            pooled = feat.max(dim=-1).values
        elif self.pool == "avgmax":
            pooled = torch.cat([feat.mean(dim=-1), feat.max(dim=-1).values], dim=1)
        elif self.pool == "attention":
            weights = self.attn(feat)
            pooled = (feat * weights).sum(dim=-1)
        else:
            raise ValueError(self.pool)
        if self.head is not None:
            return self.head(pooled).squeeze(1)
        x = self.proj(pooled)
        return self.out(x + self.block(x)).squeeze(1)


def peak_crop(x: np.ndarray, channels: list[int]) -> np.ndarray:
    score = np.abs(x[:, channels]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return resize_signal(x[start:end], FIXED_LENGTH)


def load_stack(paths: list[Path]) -> np.ndarray:
    xs = []
    for p in paths:
        x = peak_crop(load_csv12(p), CHANNELS)
        xs.append(x[:, CHANNELS].T)
    return np.stack(xs).astype(np.float32)


def normalize(train: np.ndarray, *others: np.ndarray):
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = np.where(train.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, train.std(axis=(0, 2), keepdims=True))
    out = [((x - mean) / std).astype(np.float32) for x in (train, *others)]
    return (*out, {"method": "train_zscore", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()})


def make_loader(x: np.ndarray, y: np.ndarray | None, shuffle: bool, sampler=None):
    xt = torch.tensor(x, dtype=torch.float32)
    if y is None:
        ds = TensorDataset(xt)
    else:
        ds = TensorDataset(xt, torch.tensor(y, dtype=torch.float32))
    if sampler is not None:
        return DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def random_shift(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    max_shift = int(0.20 * x.shape[-1])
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


def time_stretch(x: torch.Tensor) -> torch.Tensor:
    outs = []
    t = x.shape[-1]
    for i in range(x.shape[0]):
        scale = float(torch.empty(1, device=x.device).uniform_(0.85, 1.15).item())
        new_t = max(32, int(t * scale))
        y = F.interpolate(x[i:i+1], size=new_t, mode="linear", align_corners=False)
        if new_t > t:
            start = (new_t - t) // 2
            y = y[:, :, start:start + t]
        elif new_t < t:
            left = (t - new_t) // 2
            y = F.pad(y, (left, t - new_t - left))
        outs.append(y[0])
    return torch.stack(outs)


def apply_aug(x: torch.Tensor, aug: str, noise_bank: torch.Tensor | None) -> torch.Tensor:
    if aug == "none":
        return x
    if aug == "random_shift":
        return random_shift(x)
    if aug == "channel_dropout":
        y = x.clone()
        for i in range(y.shape[0]):
            if torch.rand(1, device=x.device).item() < 0.5:
                y[i, int(torch.randint(0, y.shape[1], (1,), device=x.device)), :] = 0.0
        return y
    if aug == "real_noise_superpose" and noise_bank is not None and len(noise_bank):
        idx = torch.randint(0, noise_bank.shape[0], (x.shape[0],), device=x.device)
        noise = noise_bank[idx]
        noise = noise / noise.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        strength = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.05, 0.25)
        return x + strength * x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6) * noise
    if aug == "gaussian_noise":
        strength = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.03, 0.10)
        return x + strength * x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6) * torch.randn_like(x)
    if aug == "colored_noise":
        noise = torch.randn_like(x)
        noise = F.avg_pool1d(noise, kernel_size=9, stride=1, padding=4)
        strength = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.03, 0.10)
        return x + strength * x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6) * noise
    if aug == "amplitude_scaling":
        scale = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.8, 1.2)
        return x * scale
    if aug == "time_mask":
        y = x.clone()
        width = int(0.10 * y.shape[-1])
        for i in range(y.shape[0]):
            start = int(torch.randint(0, y.shape[-1] - width + 1, (1,), device=x.device))
            y[i, :, start:start + width] = 0.0
        return y
    if aug == "time_stretch":
        return time_stretch(x)
    if aug == "polarity_flip":
        signs = torch.where(torch.rand(x.shape[0], 1, 1, device=x.device) < 0.5, -1.0, 1.0)
        return x * signs
    return x


def pretrain_encoder(x_pre: np.ndarray, out_dir: Path) -> Encoder1D:
    model = AutoEncoder1D(x_pre.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    loader = make_loader(x_pre, None, True)
    best = float("inf")
    for epoch in range(1, PRETRAIN_EPOCHS + 1):
        model.train()
        losses = []
        for (xb,) in loader:
            xb = xb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        mean_loss = float(np.mean(losses))
        append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "reconstruction_mse": mean_loss})
        if mean_loss < best:
            best = mean_loss
            torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
    enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
    enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
    return enc


def train_classifier(encoder_state: dict[str, torch.Tensor], cfg: dict[str, object], aug: str, x_train, y_train, x_val, y_val, noise_bank, out_dir: Path):
    encoder = Encoder1D(x_train.shape[1]).to(DEVICE)
    encoder.load_state_dict(encoder_state)
    model = PretrainedClassifier(encoder, cfg).to(DEVICE)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FINETUNE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = make_loader(x_train, y_train, True)
    val_loader = make_loader(x_val, y_val, False)
    noise_tensor = None if noise_bank is None or len(noise_bank) == 0 else torch.tensor(noise_bank, dtype=torch.float32, device=DEVICE)
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            xb = apply_aug(xb, aug, noise_tensor)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        model.eval()
        val_losses, probs, ys = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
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
        for xb, _ in make_loader(x, y, False):
            probs.extend(torch.sigmoid(model(xb.to(DEVICE))).cpu().numpy().tolist())
    return np.asarray(probs, dtype=np.float32)


def main() -> None:
    rows = []
    for fold in FOLDS:
        train_paths, y_train = list_labeled(fold, "train")
        val_paths, y_val = list_labeled(fold, "val")
        test_paths, y_test = list_labeled(fold, "test")
        unlabeled_paths = list_unlabeled(fold)
        x_train_raw = load_stack(train_paths)
        x_val_raw = load_stack(val_paths)
        x_test_raw = load_stack(test_paths)
        x_unlabeled_raw = load_stack(unlabeled_paths) if unlabeled_paths else np.zeros((0, len(CHANNELS), FIXED_LENGTH), dtype=np.float32)
        x_pre_raw = np.concatenate([x_train_raw, x_unlabeled_raw], axis=0) if len(x_unlabeled_raw) else x_train_raw
        x_pre, x_train, x_val, x_test, x_noise, scaler = normalize(x_pre_raw, x_train_raw, x_val_raw, x_test_raw, x_unlabeled_raw)
        for run_name, seed in SEED_RUNS:
            set_seed(seed)
            pre_dir = OUT_ROOT / EXPERIMENT_NAME / "pretrained_encoders" / f"fold_{fold:02d}" / run_name
            pre_dir.mkdir(parents=True, exist_ok=True)
            save_json(pre_dir / "pretrain_config.json", {
                "experiment": EXPERIMENT_NAME,
                "phase": "pretrain_encoder",
                "fold": fold,
                "seed": seed,
                "pretrain_epochs": PRETRAIN_EPOCHS,
                "files_used": [p.name for p in train_paths + unlabeled_paths],
                "normalization": scaler,
            })
            encoder = pretrain_encoder(x_pre, pre_dir)
            encoder_state = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}

            test_specs = []
            for cfg in ARCHITECTURE_TESTS:
                test_specs.append(("architecture", cfg["name"], cfg, "none"))
            base_cfg = ARCHITECTURE_TESTS[1]  # MLP head is used for augmentation comparison.
            for aug_cfg in AUGMENTATION_TESTS:
                test_specs.append(("augmentation", aug_cfg["name"], base_cfg, aug_cfg["aug"]))

            for group, name, cfg, aug in test_specs:
                out_dir = OUT_ROOT / EXPERIMENT_NAME / group / name / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {
                    "experiment": EXPERIMENT_NAME,
                    "phase": "fine_tune_binary_classifier",
                    "group": group,
                    "name": name,
                    "architecture_config": cfg,
                    "augmentation": aug,
                    "fold": fold,
                    "seed": seed,
                    "pretrain_source": str(pre_dir / "pretrained_encoder.pt"),
                    "train_files": [p.name for p in train_paths],
                    "val_files": [p.name for p in val_paths],
                    "test_files": [p.name for p in test_paths],
                })
                model, best_val, best_epoch = train_classifier(encoder_state, cfg, aug, x_train, y_train, x_val, y_val, x_noise, out_dir)
                val_prob = predict(model, x_val, y_val)
                test_prob = predict(model, x_test, y_test)
                metrics = {
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    **threshold_metrics(y_val, val_prob, y_test, test_prob),
                }
                save_json(out_dir / "metrics.json", metrics)
                rows.append({
                    "group": group,
                    "name": name,
                    "augmentation": aug,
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
