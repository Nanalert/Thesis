#!/usr/bin/env python3
"""Pretrain + denoise + classification pipeline.

Pipeline:
1. Train ADDC-style denoiser using fold train labeled + train_unlabeled files.
2. Denoise train/val/test/pretrain signals.
3. Pretrain encoder on denoised pretrain signals.
4. Fine-tune classifier on denoised labeled train files.

Strict rule:
- Validation/test files are not used for denoiser or pretraining.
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

from neural_net_test.scripts.common_nn import resize_signal, threshold_metrics, DEVICE, OUT_ROOT, SEED_RUNS, TOP4_CHANNELS, append_epoch, binary_metrics, list_labeled, list_unlabeled, load_csv12, save_json, set_seed, tune_threshold
from neural_net_test.scripts.run_addc_denoising_classification import ADDCNet1D, make_synthetic_noisy, train_denoiser, denoise_stack

EXPERIMENT_NAME = "18_pretrain_denoise_classification"
FOLDS = [1, 2, 3, 4]
CHANNELS = TOP4_CHANNELS
FIXED_LENGTH = 512
PEAK_WINDOW_ROWS = 1000
BATCH_SIZE = 8
PRETRAIN_BATCH_SIZE = 16
PRETRAIN_EPOCHS = 80
FINETUNE_EPOCHS = 80
LR_PRETRAIN = 0.001
LR_FINETUNE = 0.001
TEMPERATURE = 0.2

VARIANTS = [
    {"name": "denoise_full_ae_pretrain_classifier", "task": "full_ae"},
    {"name": "denoise_masked_ae_pretrain_classifier", "task": "masked_ae"},
    {"name": "denoise_contrastive_pretrain_classifier", "task": "contrastive"},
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
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(96, 64, 5, padding=2), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(64, 32, 7, padding=3), nn.GELU(),
            nn.Conv1d(32, channels, 9, padding=4),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ContrastiveModel(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.encoder = Encoder1D(channels)
        self.projector = nn.Sequential(nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 32))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.encoder(x).mean(dim=-1)
        return F.normalize(self.projector(pooled), dim=1)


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


class PretrainedClassifier(nn.Module):
    def __init__(self, encoder: Encoder1D) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            InceptionBlock1D(96, 96), InceptionBlock1D(96, 96), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.30), nn.Linear(96, 1)
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).squeeze(1)


def peak_crop(x: np.ndarray) -> np.ndarray:
    score = np.abs(x[:, CHANNELS]).mean(axis=1)
    center = int(np.argmax(score))
    half = PEAK_WINDOW_ROWS // 2
    start = max(0, center - half)
    end = min(x.shape[0], start + PEAK_WINDOW_ROWS)
    start = max(0, end - PEAK_WINDOW_ROWS)
    return resize_signal(x[start:end], FIXED_LENGTH)


def load_stack(paths: list[Path]) -> np.ndarray:
    return np.stack([peak_crop(load_csv12(p))[:, CHANNELS].T for p in paths]).astype(np.float32)


def normalize(pre: np.ndarray, train: np.ndarray, val: np.ndarray, test: np.ndarray):
    mean = pre.mean(axis=(0, 2), keepdims=True)
    std = np.where(pre.std(axis=(0, 2), keepdims=True) < 1e-6, 1e-6, pre.std(axis=(0, 2), keepdims=True))
    out = [((x - mean) / std).astype(np.float32) for x in [pre, train, val, test]]
    return (*out, {"method": "pretrain_zscore", "mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()})


def dl(x: np.ndarray, y: np.ndarray | None, batch_size: int, shuffle: bool):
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
    y = y * torch.empty(y.shape[0], 1, 1, device=y.device).uniform_(0.85, 1.15)
    y = y + 0.03 * y.std(dim=(1, 2), keepdim=True).clamp_min(1e-6) * torch.randn_like(y)
    return mask_signal(y, 0.10)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.T) / TEMPERATURE
    sim = sim.masked_fill(torch.eye(2*n, device=z.device).bool(), -1e9)
    labels = torch.cat([torch.arange(n, 2*n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, labels)


def pretrain_encoder(x_pre: np.ndarray, task: str, out_dir: Path) -> Encoder1D:
    if task in {"full_ae", "masked_ae"}:
        model = AutoEncoder1D(x_pre.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        best = float("inf")
        for epoch in range(1, PRETRAIN_EPOCHS + 1):
            model.train(); losses = []
            for (xb,) in dl(x_pre, None, PRETRAIN_BATCH_SIZE, True):
                xb = xb.to(DEVICE)
                inp = mask_signal(xb) if task == "masked_ae" else xb
                opt.zero_grad(); loss = loss_fn(model(inp), xb); loss.backward(); opt.step()
                losses.append(float(loss.item()))
            loss_mean = float(np.mean(losses))
            append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "loss": loss_mean})
            if loss_mean < best:
                best = loss_mean; torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
        enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
        enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
        return enc
    if task == "contrastive":
        model = ContrastiveModel(x_pre.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR_PRETRAIN, weight_decay=1e-4)
        best = float("inf")
        for epoch in range(1, PRETRAIN_EPOCHS + 1):
            model.train(); losses = []
            for (xb,) in dl(x_pre, None, PRETRAIN_BATCH_SIZE, True):
                xb = xb.to(DEVICE)
                opt.zero_grad(); loss = nt_xent(model(augment_view(xb)), model(augment_view(xb))); loss.backward(); opt.step()
                losses.append(float(loss.item()))
            loss_mean = float(np.mean(losses))
            append_epoch(out_dir / "pretrain_epoch_log.csv", {"epoch": epoch, "contrastive_loss": loss_mean})
            if loss_mean < best:
                best = loss_mean; torch.save(model.encoder.state_dict(), out_dir / "pretrained_encoder.pt")
        enc = Encoder1D(x_pre.shape[1]).to(DEVICE)
        enc.load_state_dict(torch.load(out_dir / "pretrained_encoder.pt", map_location=DEVICE))
        return enc
    raise ValueError(task)


def train_classifier(encoder_state, x_train, y_train, x_val, y_val, out_dir: Path):
    enc = Encoder1D(x_train.shape[1]).to(DEVICE); enc.load_state_dict(encoder_state)
    model = PretrainedClassifier(enc).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FINETUNE, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best = float("inf"); best_epoch = 0
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train(); losses = []
        for xb, yb in dl(x_train, y_train, BATCH_SIZE, True):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
            losses.append(float(loss.item()))
        model.eval(); val_losses=[]; probs=[]; ys=[]
        with torch.no_grad():
            for xb, yb in dl(x_val, y_val, BATCH_SIZE, False):
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb); val_losses.append(float(loss_fn(logits, yb).item()))
                probs.extend(torch.sigmoid(logits).cpu().numpy().tolist()); ys.extend(yb.cpu().numpy().tolist())
        val_loss = float(np.mean(val_losses)); threshold = tune_threshold(np.asarray(ys), np.asarray(probs))
        append_epoch(out_dir / "classifier_epoch_log.csv", {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss, "val_f1_tuned": binary_metrics(np.asarray(ys), np.asarray(probs), threshold)["f1"], "val_threshold": threshold})
        if val_loss < best:
            best = val_loss; best_epoch = epoch; torch.save(model.state_dict(), out_dir / "classifier.pt")
    model.load_state_dict(torch.load(out_dir / "classifier.pt", map_location=DEVICE))
    return model, best, best_epoch


def predict(model: nn.Module, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    model.eval(); probs=[]
    with torch.no_grad():
        for xb, _ in dl(x, y, BATCH_SIZE, False):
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
            pre_paths = train_paths + unlabeled_paths
            pre_raw = load_stack(pre_paths); train_raw = load_stack(train_paths); val_raw = load_stack(val_paths); test_raw = load_stack(test_paths)
            pre, train, val, test, scaler = normalize(pre_raw, train_raw, val_raw, test_raw)
            split = max(1, int(0.8 * len(pre)))
            for run_name, seed in SEED_RUNS:
                set_seed(seed)
                out_dir = OUT_ROOT / EXPERIMENT_NAME / variant["name"] / f"fold_{fold:02d}" / run_name
                out_dir.mkdir(parents=True, exist_ok=True)
                save_json(out_dir / "config.json", {"experiment": EXPERIMENT_NAME, "variant": variant, "fold": fold, "seed": seed, "normalization": scaler, "pretrain_files": [p.name for p in pre_paths], "train_files": [p.name for p in train_paths], "val_files": [p.name for p in val_paths], "test_files": [p.name for p in test_paths]})
                denoiser = train_denoiser(pre[:split], pre[split:] if split < len(pre) else pre[:1], out_dir / "denoiser", seed)
                pre_d = denoise_stack(denoiser, pre); train_d = denoise_stack(denoiser, train); val_d = denoise_stack(denoiser, val); test_d = denoise_stack(denoiser, test)
                encoder = pretrain_encoder(pre_d, variant["task"], out_dir)
                encoder_state = {k: v.detach().cpu() for k, v in encoder.state_dict().items()}
                model, best_val, best_epoch = train_classifier(encoder_state, train_d, y_train, val_d, y_val, out_dir)
                val_prob = predict(model, val_d, y_val); test_prob = predict(model, test_d, y_test)
                metrics = {"best_val_loss": best_val, "best_epoch": best_epoch, **threshold_metrics(y_val, val_prob, y_test, test_prob)}
                save_json(out_dir / "metrics.json", metrics)
                rows.append({"variant": variant["name"], "task": variant["task"], "fold": fold, "run": run_name, "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val, "test_f1_tuned": metrics["test_tuned_threshold"]["f1"], "test_accuracy_tuned": metrics["test_tuned_threshold"]["accuracy"], "test_balanced_accuracy_tuned": metrics["test_tuned_threshold"]["balanced_accuracy"], "test_recall_tuned": metrics["test_tuned_threshold"]["recall"], "test_specificity_tuned": metrics["test_tuned_threshold"]["specificity"], "test_roc_auc": metrics["test_tuned_threshold"]["roc_auc"], "test_pr_auc": metrics["test_tuned_threshold"]["pr_auc"]})
    save_json(OUT_ROOT / EXPERIMENT_NAME / "summary.json", rows)
    print(json.dumps(rows[-5:], indent=2))

if __name__ == "__main__":
    main()
