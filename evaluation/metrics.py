"""Reconstruction error metrics, computed in patient-normalized [0,1]
detector space (no denormalization back to raw detector counts)."""

import numpy as np


def patient_mae(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - target)))


def patient_rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - target) ** 2)))


def channel_mae(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean absolute error per detector channel, shape (detector_width,)."""
    abs_error = np.abs(prediction - target)
    return abs_error.mean(axis=0)
