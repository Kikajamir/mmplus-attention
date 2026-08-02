"""Leave-One-Patient-Out split generation and fold selection."""

from pathlib import Path

from sklearn.model_selection import LeaveOneOut

from configs.config import FOLD


def lopo_splits(patient_files: list[Path]) -> list[tuple]:
    """All Leave-One-Patient-Out `(train_idx, test_idx)` splits, in the
    order of `patient_files`.
    """
    loo = LeaveOneOut()
    return list(loo.split(patient_files))


def select_fold(
    patient_files: list[Path],
    splits: list[tuple],
    fold: int = FOLD,
) -> tuple[list[Path], list[Path]]:
    """Resolve one LOPO fold's `(train_files, test_files)`."""
    train_idx, test_idx = splits[fold]
    train_files = [patient_files[i] for i in train_idx]
    test_files = [patient_files[i] for i in test_idx]
    return train_files, test_files
