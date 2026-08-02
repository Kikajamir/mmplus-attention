"""Scale factor computation and sinogram normalization."""

import numpy as np


def compute_scale_factors(
    sinograms: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, dict[str, float]], float]:
    """Per-patient delivered max, plus the max across all patients."""
    scale_factors: dict[str, dict[str, float]] = {}
    global_max = 0.0

    for pid, data in sinograms.items():
        patient_max = data["delivered"].max()
        scale_factors[pid] = {"patient_max": patient_max}
        global_max = max(global_max, patient_max)

    return scale_factors, global_max


def normalize_sinograms(
    sinograms: dict[str, dict[str, np.ndarray]],
    scale_factors: dict[str, dict[str, float]],
    global_max: float,
) -> None:
    """Add `planned_norm`, `delivered_patient`, `delivered_global`,
    `delivered_log` to every patient's entry, in place.
    """
    for pid, data in sinograms.items():
        planned = data["planned"].astype(np.float32)
        delivered = data["delivered"].astype(np.float32)

        # Planned is already normalized (leaf-open-time fraction).
        data["planned_norm"] = planned

        patient_max = scale_factors[pid]["patient_max"]
        data["delivered_patient"] = delivered / patient_max

        data["delivered_global"] = delivered / global_max

        log_image = np.log1p(delivered)
        data["delivered_log"] = log_image / log_image.max()
