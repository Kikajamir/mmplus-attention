"""Fixed-length padding of the projection dimension (storage only --
the training pipeline in `data/dataset.py` operates on unpadded arrays).
"""

import numpy as np


def pad_sinogram(
    image: np.ndarray,
    target_rows: int,
    pad_value: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad `image` (projections, channels) to `target_rows` projections.

    Returns `(padded_image, projection_mask)` where `mask[i] == 1` for
    real (non-padded) rows.
    """
    rows, cols = image.shape

    if rows > target_rows:
        raise ValueError(
            f"Input has {rows} projections, greater than target {target_rows}"
        )

    padded = np.full((target_rows, cols), pad_value, dtype=np.float32)
    padded[:rows] = image

    mask = np.zeros(target_rows, dtype=np.uint8)
    mask[:rows] = 1

    return padded, mask


def pad_vector(vector: np.ndarray, target_length: int, pad_value: float) -> np.ndarray:
    """Pad a 1D metadata vector to `target_length`."""
    padded = np.full(target_length, pad_value, dtype=np.float32)
    padded[: len(vector)] = vector
    return padded


def pad_dataset(
    sinograms: dict[str, dict[str, np.ndarray]],
    target_projections: int,
    pad_value: float,
) -> None:
    """Add `planned_pad`, `projection_mask`, `patient_pad`, `global_pad`,
    `log_pad` to every patient's entry, in place.
    """
    for data in sinograms.values():
        data["planned_pad"], mask = pad_sinogram(
            data["planned_norm"], target_projections, pad_value
        )
        data["projection_mask"] = mask

        data["patient_pad"], _ = pad_sinogram(
            data["delivered_patient"], target_projections, pad_value
        )
        data["global_pad"], _ = pad_sinogram(
            data["delivered_global"], target_projections, pad_value
        )
        data["log_pad"], _ = pad_sinogram(
            data["delivered_log"], target_projections, pad_value
        )
