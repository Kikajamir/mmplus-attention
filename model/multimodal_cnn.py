"""Full multimodal CNN: planned sinogram + projection metadata ->
predicted delivered detector sinogram.
"""

import torch
import torch.nn as nn

from configs.config import CHANNEL_EXPAND_OUT, FUSION_REFINEMENT_CHANNELS
from model.cnn_encoder import CNNEncoder
from model.detector_decoder import DetectorDecoder
from model.feature_fusion import FeatureFusion
from model.fusion_refinement import FusionRefinement
from model.leaf_attention import AttentionBlock
from model.metadata_encoder import MetadataEncoder
from model.width_expansion import WidthExpansionBlock


class MultimodalCNN(nn.Module):
    """Assembles every block into the full forward pass.

    `width_block` (`WidthExpansionBlock`) is the one component future
    experiments swap out -- everything else here stays fixed.
    """

    def __init__(self) -> None:
        super().__init__()

        self.image_encoder = CNNEncoder()
        self.metadata_encoder = MetadataEncoder()
        self.fusion = FeatureFusion()
        self.refinement = FusionRefinement()
        self.attention = AttentionBlock(channels=FUSION_REFINEMENT_CHANNELS)

        self.channel_expand = nn.Sequential(
            nn.Conv2d(FUSION_REFINEMENT_CHANNELS, CHANNEL_EXPAND_OUT, kernel_size=3, padding=1),
            nn.BatchNorm2d(CHANNEL_EXPAND_OUT),
            nn.ReLU(inplace=True),
        )

        self.width_block = WidthExpansionBlock()
        self.decoder = DetectorDecoder()

    def forward(self, planned: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        image = self.image_encoder(planned)
        meta = self.metadata_encoder(metadata)

        x = self.fusion(image, meta)
        x = self.refinement(x)
        x = self.attention(x)

        x = self.channel_expand(x)
        x = self.width_block(x)

        out = self.decoder(x)
        return out
