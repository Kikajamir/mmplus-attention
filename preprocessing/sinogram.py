"""Planned/delivered sinogram construction from raw CSV frames."""

import numpy as np
import pandas as pd

from configs.config import METADATA_COLUMNS


def build_sinograms(
    patients: dict[str, dict[str, pd.DataFrame]],
) -> dict[str, dict[str, np.ndarray]]:
    """Strip the leading metadata columns to get planned/delivered arrays.

    `planned` -> (projections, 64) leaf-open-time sinogram.
    `delivered` -> (projections, 640) raw detector sinogram.
    """
    sinograms: dict[str, dict[str, np.ndarray]] = {}

    for pid, data in patients.items():
        planned = data["planned"].iloc[:, METADATA_COLUMNS:].to_numpy()
        delivered = data["delivered"].iloc[:, METADATA_COLUMNS:].to_numpy()

        sinograms[pid] = {
            "planned": planned,
            "delivered": delivered,
        }

    return sinograms


def flip_delivered(sinograms: dict[str, dict[str, np.ndarray]]) -> None:
    """Flip every patient's delivered sinogram left-right, in place."""
    for pid in sinograms:
        sinograms[pid]["delivered"] = np.fliplr(sinograms[pid]["delivered"])
