"""Patient discovery and TomoDirect exclusion."""

from pathlib import Path


def discover_patients(data_root: Path) -> list[Path]:
    """Return patient directories under `data_root`, sorted by numeric ID.

    Matches directories named `P<int>` (e.g. `P1`, `P24`).
    """
    return sorted(
        (p for p in data_root.iterdir() if p.is_dir() and p.name.startswith("P")),
        key=lambda p: int(p.name[1:]),
    )


def exclude_tomodirect(
    patient_dirs: list[Path],
    excluded: set[str],
) -> list[Path]:
    """Drop TomoDirect patients (`excluded`) from `patient_dirs`."""
    return [p for p in patient_dirs if p.name not in excluded]
