"""Evaluation orchestration: load a checkpoint, reconstruct held-out
patient(s), save predictions, compute metrics, render plots.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from configs.config import (
    CHECKPOINT_FILENAME,
    DEVICE,
    EXPERIMENTS_DIR,
    FOLD,
    PROCESSED_DATASET_DIR,
)
from data.patient_index import list_patient_files
from evaluation import analysis, plots
from evaluation.metrics import channel_mae, patient_mae, patient_rmse
from evaluation.reconstruct import predict_patient
from model.multimodal_cnn import MultimodalCNN
from training.split import lopo_splits, select_fold

logger = logging.getLogger(__name__)


def evaluate_patient(
    patient_file: Path,
    model: torch.nn.Module,
    output_dir: Path,
    device: torch.device = DEVICE,
) -> dict[str, float]:
    """Reconstruct one patient, save `prediction_results.npz`, metrics,
    and every notebook plot under `output_dir`.
    """
    planned, target, prediction, coverage = predict_patient(patient_file, model, device)

    predictions_dir = output_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        predictions_dir / f"{patient_file.stem}.npz",
        planned=planned,
        target=target,
        prediction=prediction,
        coverage=coverage,
    )

    mae = patient_mae(prediction, target)
    rmse = patient_rmse(prediction, target)
    ch_mae = channel_mae(prediction, target)

    gt_peaks, pred_peaks, peak_error = analysis.peak_analysis(prediction, target)
    peak_stats = analysis.peak_statistics(peak_error)

    proj_mae = analysis.projection_mae(prediction, target)
    variance_proj, _ = analysis.projection_variance(target)
    active_channels = analysis.active_channel_counts(target)

    r_peak, p_peak = analysis.correlation(gt_peaks, proj_mae)
    r_var, p_var = analysis.correlation(variance_proj, proj_mae)
    r_active, p_active = analysis.correlation(active_channels, proj_mae)

    plots_dir = output_dir / "plots" / patient_file.stem
    plots_dir.mkdir(parents=True, exist_ok=True)

    figures = {
        "whole_patient": plots.plot_whole_patient_comparison(planned, target, prediction),
        "error_map": plots.plot_error_map(prediction, target),
        "single_projection": plots.plot_single_projection(target, prediction),
        "consecutive_projections": plots.plot_consecutive_projections(target, prediction),
        "channel_mae": plots.plot_channel_mae(ch_mae),
        "peak_calibration": plots.plot_peak_calibration(gt_peaks, pred_peaks),
        "peak_error": plots.plot_peak_error_across_projections(peak_error),
        "peak_vs_mae": plots.plot_peak_vs_mae(gt_peaks, proj_mae, fit_line=True),
        "variance_vs_mae": plots.plot_variance_vs_mae(variance_proj, proj_mae),
    }
    for name, fig in figures.items():
        fig.savefig(plots_dir / f"{name}.png", dpi=150)

    metrics = {
        "patient": patient_file.stem,
        "mae": mae,
        "rmse": rmse,
        "mean_peak_error": peak_stats["mean_peak_error"],
        "mean_abs_peak_error": peak_stats["mean_abs_peak_error"],
        "peak_vs_mae_pearson_r": r_peak,
        "peak_vs_mae_pearson_p": p_peak,
        "variance_vs_mae_pearson_r": r_var,
        "variance_vs_mae_pearson_p": p_var,
        "active_channels_vs_mae_pearson_r": r_active,
        "active_channels_vs_mae_pearson_p": p_active,
    }

    logger.info("Patient %s | MAE=%.6f | RMSE=%.6f", patient_file.stem, mae, rmse)
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Evaluate a trained mmplus_attention checkpoint.")
    parser.add_argument("--processed-dataset-dir", type=Path, default=PROCESSED_DATASET_DIR)
    parser.add_argument("--fold", type=int, default=FOLD)
    parser.add_argument("--experiment-name", type=str, default="baseline")
    args = parser.parse_args()

    experiment_dir = EXPERIMENTS_DIR / args.experiment_name
    checkpoint_path = experiment_dir / "checkpoints" / CHECKPOINT_FILENAME

    patient_files = list_patient_files(args.processed_dataset_dir)
    splits = lopo_splits(patient_files)
    _, test_files = select_fold(patient_files, splits, args.fold)

    model = MultimodalCNN().to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model.eval()

    for patient_file in test_files:
        evaluate_patient(patient_file, model, experiment_dir)


if __name__ == "__main__":
    main()
