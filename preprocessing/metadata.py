"""Per-projection metadata extraction (gantry angle, couch position,
projection number) and padding.
"""

import numpy as np
import pandas as pd

from configs.config import COL_GANTRY, COL_POSITION, COL_PROJECTION, PAD_VALUE, TARGET_PROJECTIONS
from preprocessing.padding import pad_vector


def extract_projection_metadata(
    sinograms: dict[str, dict[str, np.ndarray]],
    patients: dict[str, dict[str, pd.DataFrame]],
) -> None:
    """Add `gantry_angle`, `position_mm`, `projection_number` to every
    patient's entry, in place, read from the `planned` CSV frame.
    """
    for pid, data in sinograms.items():
        planned_df = patients[pid]["planned"]

        data["gantry_angle"] = planned_df[COL_GANTRY].to_numpy(np.float32)
        data["position_mm"] = planned_df[COL_POSITION].to_numpy(np.float32)
        data["projection_number"] = planned_df[COL_PROJECTION].to_numpy(np.int32)


def pad_projection_metadata(
    sinograms: dict[str, dict[str, np.ndarray]],
    target_length: int = TARGET_PROJECTIONS,
    pad_value: float = PAD_VALUE,
) -> None:
    """Add `gantry_pad`, `position_pad`, `projection_pad` to every
    patient's entry, in place.
    """
    for data in sinograms.values():
        data["gantry_pad"] = pad_vector(data["gantry_angle"], target_length, pad_value)
        data["position_pad"] = pad_vector(data["position_mm"], target_length, pad_value)
        data["projection_pad"] = pad_vector(
            data["projection_number"].astype(np.float32), target_length, pad_value
        )
