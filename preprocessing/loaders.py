"""CSV loading for planned/machine/delivered patient data."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_FILENAME_TO_KEY = {
    "planned.csv": "planned",
    "f1.csv": "machine",
    "d1.csv": "delivered",
}


def load_patient_csvs(patient_dirs: list[Path]) -> dict[str, dict[str, pd.DataFrame]]:
    """Load `planned.csv`, `F1.csv`, `D1.csv` for every patient directory.

    Returns `{patient_id: {"planned": df, "machine": df, "delivered": df}}`.
    A patient's dict only contains the keys for CSVs actually found.
    """
    patients: dict[str, dict[str, pd.DataFrame]] = {}

    for patient_dir in patient_dirs:
        pid = patient_dir.name
        patients[pid] = {}

        for file in patient_dir.glob("*.csv"):
            key = _FILENAME_TO_KEY.get(file.name.lower())
            if key is not None:
                patients[pid][key] = pd.read_csv(file)

    logger.info("Loaded %d patients.", len(patients))
    return patients
