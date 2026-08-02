"""All notebook evaluation visualizations, as importable functions
returning `matplotlib.figure.Figure` objects (no implicit `plt.show()`).
"""

import numpy as np
from matplotlib.figure import Figure
import matplotlib.pyplot as plt


def plot_training_curve(train_history: list[float], val_history: list[float]) -> Figure:
    fig = plt.figure(figsize=(8, 5))
    plt.plot(train_history, label="Train")
    plt.plot(val_history, label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("L1 Loss")
    plt.title("Training Curve")
    plt.legend()
    plt.grid(True)
    return fig


def plot_whole_patient_comparison(planned: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> Figure:
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))

    axes[0].imshow(planned, cmap="gray", aspect="auto")
    axes[0].set_title("Planned LOT")
    axes[0].set_xlabel("Leaf")
    axes[0].set_ylabel("Projection")

    axes[1].imshow(target, cmap="gray", aspect="auto")
    axes[1].set_title("Ground Truth Detector")
    axes[1].set_xlabel("Detector Channel")
    axes[1].set_ylabel("Projection")

    axes[2].imshow(prediction, cmap="gray", aspect="auto")
    axes[2].set_title("Predicted Detector")
    axes[2].set_xlabel("Detector Channel")
    axes[2].set_ylabel("Projection")

    fig.tight_layout()
    return fig


def plot_error_map(prediction: np.ndarray, target: np.ndarray) -> Figure:
    error = np.abs(prediction - target)

    fig = plt.figure(figsize=(12, 7))
    plt.imshow(error, cmap="hot", aspect="auto")
    plt.colorbar(label="Absolute Error")
    plt.title("Whole Patient Error Map")
    plt.xlabel("Detector Channel")
    plt.ylabel("Projection")
    return fig


def plot_single_projection(target: np.ndarray, prediction: np.ndarray, projection_id: int | None = None) -> Figure:
    if projection_id is None:
        projection_id = len(target) // 2

    fig = plt.figure(figsize=(14, 5))
    plt.plot(target[projection_id], label="Ground Truth", linewidth=2)
    plt.plot(prediction[projection_id], "--", label="Prediction", linewidth=2)
    plt.title(f"Projection {projection_id}")
    plt.xlabel("Detector Channel")
    plt.ylabel("Normalized Detector Response")
    plt.grid(True)
    plt.legend()
    return fig


def plot_consecutive_projections(target: np.ndarray, prediction: np.ndarray, center_projection: int | None = None, num_plots: int = 9) -> Figure:
    if center_projection is None:
        center_projection = len(target) // 2

    start_projection = center_projection - num_plots // 2

    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        p = start_projection + i
        ax.plot(target[p], label="Ground Truth", linewidth=2)
        ax.plot(prediction[p], "--", label="Prediction", linewidth=2)
        ax.set_title(f"Projection {p}")
        ax.grid(True)

    axes[0].legend()
    fig.tight_layout()
    return fig


def plot_consecutive_alignment(target: np.ndarray, prediction: np.ndarray, center: int = 760, window: int = 20) -> Figure:
    fig, ax = plt.subplots(1, 2, figsize=(12, 8))

    ax[0].imshow(target[center - window : center + window], cmap="gray", aspect="auto")
    ax[0].set_title("Ground Truth")

    ax[1].imshow(prediction[center - window : center + window], cmap="gray", aspect="auto")
    ax[1].set_title("Prediction")

    fig.tight_layout()
    return fig


def plot_channel_mae(channel_mae: np.ndarray) -> Figure:
    fig = plt.figure(figsize=(14, 5))
    plt.plot(channel_mae, linewidth=2, color="tab:blue")
    plt.xlabel("Detector Channel")
    plt.ylabel("Mean Absolute Error")
    plt.title("Mean Absolute Error per Detector Channel")
    plt.grid(True)
    return fig


def plot_peak_calibration(gt_peaks: np.ndarray, pred_peaks: np.ndarray) -> Figure:
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(gt_peaks, pred_peaks, s=18, alpha=0.7)
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("Ground Truth Peak")
    plt.ylabel("Predicted Peak")
    plt.title("Peak Calibration")
    plt.grid(True)
    return fig


def plot_peak_error_across_projections(peak_error: np.ndarray) -> Figure:
    fig = plt.figure(figsize=(12, 4))
    plt.plot(peak_error)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Projection")
    plt.ylabel("Peak Error")
    plt.title("Peak Error Across Projections")
    plt.grid(True)
    return fig


def plot_peak_vs_mae(peak_gt: np.ndarray, mae_projection: np.ndarray, fit_line: bool = False) -> Figure:
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(peak_gt, mae_projection, alpha=0.6)

    if fit_line:
        coef = np.polyfit(peak_gt, mae_projection, 1)
        x = np.linspace(0, 1, 100)
        plt.plot(x, np.poly1d(coef)(x), color="red", linewidth=2, label=f"Slope = {coef[0]:.3f}")
        plt.legend()

    plt.xlabel("Ground Truth Peak")
    plt.ylabel("Projection MAE")
    plt.title("Does Error Increase with Peak Intensity?" if not fit_line else "Projection Error vs Peak Intensity")
    plt.grid(True)
    return fig


def plot_variance_vs_mae(variance_projection: np.ndarray, mae_projection: np.ndarray) -> Figure:
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(variance_projection, mae_projection, alpha=0.6)

    coef = np.polyfit(variance_projection, mae_projection, 1)
    x = np.linspace(variance_projection.min(), variance_projection.max(), 100)
    plt.plot(x, np.poly1d(coef)(x), color="red", linewidth=2)

    plt.xlabel("Projection Variance")
    plt.ylabel("Projection MAE")
    plt.title("Projection Error vs Detector Variance")
    plt.grid(True)
    return fig
