"""Fuses per-projection metadata features into the image feature map."""

import torch
import torch.nn as nn


class FeatureFusion(nn.Module):
    """Broadcasts metadata features across detector width and
    concatenates them onto the image feature channels.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        image_features: torch.Tensor,
        metadata_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        image_features: (B, 32, window, leaves)
        metadata_features: (B, window, 32)
        """
        metadata_features = metadata_features.permute(0, 2, 1)
        # (B, 32, window)

        metadata_features = metadata_features.unsqueeze(-1)
        # (B, 32, window, 1)

        metadata_features = metadata_features.repeat(1, 1, 1, image_features.shape[-1])
        # (B, 32, window, leaves)

        fused = torch.cat([image_features, metadata_features], dim=1)
        # (B, 64, window, leaves)

        return fused
