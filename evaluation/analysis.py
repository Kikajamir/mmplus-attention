"""Peak-calibration and projection-wise error-correlation analysis."""

import numpy as np
from scipy.stats import pearsonr


def peak_analysis(prediction: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-projection peak (max over detector channels) for ground
    truth and prediction, plus their signed error.
    """
    gt_peaks = target.max(axis=1)
    pred_peaks = prediction.max(axis=1)
    peak_error = pred_peaks - gt_peaks
    return gt_peaks, pred_peaks, peak_error


def peak_statistics(peak_error: np.ndarray) -> dict[str, float]:
    return {
        "mean_peak_error": float(peak_error.mean()),
        "mean_abs_peak_error": float(np.abs(peak_error).mean()),
        "max_overestimation": float(peak_error.max()),
        "max_underestimation": float(peak_error.min()),
    }


def projection_mae(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean absolute error per projection, shape (n_projections,)."""
    return np.abs(prediction - target).mean(axis=1)


def projection_variance(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-projection variance and std of the ground-truth detector row."""
    return target.var(axis=1), target.std(axis=1)


def active_channel_counts(target: np.ndarray, threshold: float = 1e-4) -> np.ndarray:
    """Number of detector channels above `threshold`, per projection."""
    return (target > threshold).sum(axis=1)


def correlation(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Pearson correlation `(r, p_value)`."""
    r, p = pearsonr(x, y)
    return float(r), float(p)
