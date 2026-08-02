"""Orchestrates preprocessing end-to-end: raw CSVs -> processed_dataset/*.npz.

Mirrors `02-sinogram-preparation.ipynb` cell order exactly:
discover -> exclude TomoDirect -> load CSVs -> build sinograms -> flip
delivered -> scale factors -> normalize -> pad -> dataset_summary.csv ->
extract projection metadata -> pad metadata -> save per-patient npz.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from configs.config import (
    DATA_ROOT,
    EXCLUDED_PATIENTS,
    PAD_VALUE,
    PROCESSED_DATASET_DIR,
    TARGET_PROJECTIONS,
)
from preprocessing.discover import discover_patients, exclude_tomodirect
from preprocessing.loaders import load_patient_csvs
from preprocessing.metadata import extract_projection_metadata, pad_projection_metadata
from preprocessing.normalize import compute_scale_factors, normalize_sinograms
from preprocessing.padding import pad_dataset
from preprocessing.sinogram import build_sinograms, flip_delivered

logger = logging.getLogger(__name__)


def save_dataset_summary(
    sinograms: dict[str, dict[str, np.ndarray]],
    scale_factors: dict[str, dict[str, float]],
    save_dir: Path,
) -> pd.DataFrame:
    """Write `dataset_summary.csv` and return it as a DataFrame."""
    rows = []
    for pid, data in sinograms.items():
        rows.append(
            {
                "Patient_ID": pid,
                "Original_Projections": data["planned"].shape[0],
                "Planned_Shape": str(data["planned_pad"].shape),
                "Delivered_Shape": str(data["patient_pad"].shape),
                "Patient_Max": scale_factors[pid]["patient_max"],
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(save_dir / "dataset_summary.csv", index=False)
    return summary


def save_patient_npz(
    pid: str,
    data: dict[str, np.ndarray],
    scale_factors: dict[str, dict[str, float]],
    global_max: float,
    save_dir: Path,
) -> None:
    """Write one patient's compressed `.npz`, matching the notebook's
    21-key schema exactly.
    """
    np.savez_compressed(
        save_dir / f"{pid}.npz",
        projection_number=data["projection_number"],
        gantry_angle=data["gantry_angle"],
        position_mm=data["position_mm"],
        projection_pad=data["projection_pad"],
        gantry_pad=data["gantry_pad"],
        position_pad=data["position_pad"],
        patient_id=pid,
        num_projections=data["planned"].shape[0],
        planned_raw=data["planned"],
        delivered_raw=data["delivered"],
        planned_norm=data["planned_norm"],
        delivered_patient=data["delivered_patient"],
        delivered_global=data["delivered_global"],
        delivered_log=data["delivered_log"],
        planned_pad=data["planned_pad"],
        patient_pad=data["patient_pad"],
        global_pad=data["global_pad"],
        log_pad=data["log_pad"],
        projection_mask=data["projection_mask"],
        patient_max=scale_factors[pid]["patient_max"],
        global_max=global_max,
    )


def build_dataset(
    data_root: Path = DATA_ROOT,
    save_dir: Path = PROCESSED_DATASET_DIR,
    excluded: set[str] = EXCLUDED_PATIENTS,
) -> pd.DataFrame:
    """Run the full preprocessing pipeline and save every patient's npz.

    Returns the `dataset_summary.csv` DataFrame.
    """
    patient_dirs = discover_patients(data_root)
    patient_dirs = exclude_tomodirect(patient_dirs, excluded)
    logger.info("Patients remaining: %d", len(patient_dirs))

    patients = load_patient_csvs(patient_dirs)

    sinograms = build_sinograms(patients)
    flip_delivered(sinograms)

    scale_factors, global_max = compute_scale_factors(sinograms)
    normalize_sinograms(sinograms, scale_factors, global_max)

    pad_dataset(sinograms, TARGET_PROJECTIONS, PAD_VALUE)

    save_dir.mkdir(parents=True, exist_ok=True)
    summary = save_dataset_summary(sinograms, scale_factors, save_dir)

    extract_projection_metadata(sinograms, patients)
    pad_projection_metadata(sinograms)

    for pid, data in sinograms.items():
        save_patient_npz(pid, data, scale_factors, global_max, save_dir)

    logger.info("Saved %d patients.", len(sinograms))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Build the mmplus_attention processed dataset.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--save-dir", type=Path, default=PROCESSED_DATASET_DIR)
    args = parser.parse_args()

    build_dataset(data_root=args.data_root, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
