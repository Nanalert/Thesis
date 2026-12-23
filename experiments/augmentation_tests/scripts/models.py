#!/usr/bin/env python3
"""Simple model definitions for pretrain and fine-tune."""

from __future__ import annotations

from torch import nn


class PretrainEncoder(nn.Sequential):
    """Encoder used in both pretraining and fine-tuning."""

    def __init__(self, input_dim: int, latent_dim: int = 32) -> None:
        super().__init__(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )


class PretrainDecoder(nn.Sequential):
    """Decoder used only in autoencoder pretraining."""

    def __init__(self, input_dim: int, latent_dim: int = 32) -> None:
        super().__init__(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )


class PretrainAutoencoder(nn.Module):
    """Autoencoder for unlabeled pretraining."""

    def __init__(self, input_dim: int, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = PretrainEncoder(input_dim, latent_dim)
        self.decoder = PretrainDecoder(input_dim, latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


class FineTuneClassifier(nn.Module):
    """Fine-tune model: encoder plus classifier head."""

    def __init__(self, encoder: nn.Module, latent_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.Softplus(),
            nn.Linear(64, 32),
            nn.Softplus(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z).squeeze(-1)
