"""Decodes the width-expanded feature map to a single-channel detector
sinogram prediction.
"""

import torch
import torch.nn as nn

from configs.config import CHANNEL_EXPAND_OUT, DETECTOR_DECODER_CHANNELS


class DetectorDecoder(nn.Module):
    """Three conv stages collapsing channels down to 1, ReLU-activated
    output (delivered detector signal is non-negative).
    """

    def __init__(self) -> None:
        super().__init__()

        c1, c2 = DETECTOR_DECODER_CHANNELS

        self.decoder = nn.Sequential(
            nn.Conv2d(CHANNEL_EXPAND_OUT, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, 1, kernel_size=1),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)
