"""Inception classifier used in the four-fold study."""
import torch
from torch import nn


class InceptionBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, activation: str) -> None:
        super().__init__()
        branch = out_ch // 4
        self.b1 = nn.Conv1d(in_ch, branch, 3, padding=1)
        self.b2 = nn.Conv1d(in_ch, branch, 9, padding=4)
        self.b3 = nn.Conv1d(in_ch, branch, 21, padding=10)
        self.b4 = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(in_ch, branch, 1))
        self.bn = nn.BatchNorm1d(branch * 4)
        self.activation = {"gelu": nn.GELU, "relu": nn.ReLU, "elu": nn.ELU}[activation]()
        self.skip = nn.Conv1d(in_ch, branch * 4, 1) if in_ch != branch * 4 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.activation(self.bn(y) + self.skip(x))


class InceptionNet1D(nn.Module):
    def __init__(self, channels: int, activation: str) -> None:
        super().__init__()
        self.net = nn.Sequential(
            InceptionBlock1D(channels, 64, activation),
            InceptionBlock1D(64, 64, activation),
            InceptionBlock1D(64, 96, activation),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(96, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)
