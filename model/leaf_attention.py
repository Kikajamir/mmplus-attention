"""Self-attention across the leaf/width axis, per projection row."""

import torch
import torch.nn as nn

from configs.config import ATTENTION_HEADS, FUSION_REFINEMENT_CHANNELS


class AttentionBlock(nn.Module):
    """Multi-head self-attention over the leaf dimension.

    Each projection row is treated as an independent sequence of length
    `W` (leaves), batched over `B*H` (batch * window). Residual + LayerNorm.
    """

    def __init__(self, channels: int = FUSION_REFINEMENT_CHANNELS) -> None:
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=ATTENTION_HEADS,
            batch_first=True,
        )

        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, Projection, Leaf)
        B, C, H, W = x.shape

        x = x.permute(0, 2, 3, 1)
        # (B, H, W, C)

        x = x.reshape(B * H, W, C)

        attn_out, _ = self.attention(x, x, x)

        x = self.norm(x + attn_out)

        x = x.reshape(B, H, W, C)

        x = x.permute(0, 3, 1, 2)

        return x
