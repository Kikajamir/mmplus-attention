"""Refines the fused image+metadata feature map."""

import torch
import torch.nn as nn

from configs.config import FUSION_REFINEMENT_CHANNELS


class FusionRefinement(nn.Module):
    """Two conv/BN/ReLU stages at constant channel width."""

    def __init__(self) -> None:
        super().__init__()

        c = FUSION_REFINEMENT_CHANNELS

        self.block = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
