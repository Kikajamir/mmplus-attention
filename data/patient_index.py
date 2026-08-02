"""Listing of processed per-patient `.npz` files."""

from pathlib import Path


def list_patient_files(processed_dataset_dir: Path) -> list[Path]:
    """Sorted `.npz` file listing.

    Uses `Path`'s default (lexicographic) sort, matching the notebook's
    `sorted(DATASET_DIR.glob("*.npz"))` -- NOT numeric patient-ID order
    (e.g. P1, P10, P11, ..., P2, P20, ...).
    """
    return sorted(processed_dataset_dir.glob("*.npz"))
