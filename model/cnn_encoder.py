"""Planned-sinogram CNN encoder."""

import torch
import torch.nn as nn

from configs.config import CNN_ENCODER_CHANNELS


class CNNEncoder(nn.Module):
    """Two conv/BN/ReLU stages over the planned sinogram image."""

    def __init__(self) -> None:
        super().__init__()

        c1, c2 = CNN_ENCODER_CHANNELS

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=c1, out_channels=c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, window, leaves)
        x = self.encoder(x)
        # (B, 32, window, leaves)
        return x
