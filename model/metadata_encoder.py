"""Per-projection metadata encoder."""

import torch
import torch.nn as nn

from configs.config import METADATA_HIDDEN_DIM, METADATA_OUT_DIM, NUM_METADATA_FEATURES


class MetadataEncoder(nn.Module):
    """Maps (projection number, gantry angle, couch position) to a
    32-dim feature per projection.
    """

    def __init__(self) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(NUM_METADATA_FEATURES, METADATA_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(METADATA_HIDDEN_DIM, METADATA_OUT_DIM),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, window, 3)
        x = self.encoder(x)
        # (B, window, 32)
        return x
