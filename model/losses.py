"""Continuous intensity-weighted Huber loss."""

import torch
import torch.nn as nn

from configs.config import LOSS_DELTA, LOSS_HIGH_WEIGHT, LOSS_THRESHOLD


class WeightedHuberLoss(nn.Module):
    """Huber loss with per-pixel weight `1 + (high_weight - 1) * target^2`,
    up-weighting high-intensity detector regions.

    `threshold` is accepted for fidelity with the source notebook's
    constructor but is never read in `forward()` -- a dead parameter
    there, preserved as-is rather than silently dropped or wired in.
    """

    def __init__(
        self,
        delta: float = LOSS_DELTA,
        high_weight: float = LOSS_HIGH_WEIGHT,
        threshold: float = LOSS_THRESHOLD,
    ) -> None:
        super().__init__()

        self.delta = delta
        self.high_weight = high_weight
        self.threshold = threshold

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        error = prediction - target
        abs_error = torch.abs(error)

        quadratic = torch.clamp(abs_error, max=self.delta)
        linear = abs_error - quadratic

        huber = 0.5 * quadratic**2 + self.delta * linear

        # Continuous intensity-aware weighting.
        weights = 1.0 + (self.high_weight - 1.0) * target.pow(2)

        loss = weights * huber

        return loss.mean()
