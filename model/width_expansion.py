"""Expands the leaf-width axis to the detector-channel width.

Isolated in its own module by design: this is the ONLY block future
experiments replace (see CLAUDE.md's research roadmap -- deterministic
imaging geometry vs. this learned linear expansion). Every other block
stays untouched across experiments.
"""

import torch
import torch.nn as nn

from configs.config import NUM_DETECTOR_CHANNELS, NUM_LEAVES


class WidthExpansionBlock(nn.Module):
    """Learned linear projection from leaf width to detector width."""

    def __init__(
        self,
        input_width: int = NUM_LEAVES,
        output_width: int = NUM_DETECTOR_CHANNELS,
    ) -> None:
        super().__init__()

        self.projection = nn.Linear(input_width, output_width)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)
        x = self.activation(x)
        return x
