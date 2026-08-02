import numpy as np
import pandas as pd
import pytest

from preprocessing.discover import discover_patients, exclude_tomodirect
from preprocessing.metadata import extract_projection_metadata, pad_projection_metadata
from preprocessing.normalize import compute_scale_factors, normalize_sinograms
from preprocessing.padding import pad_sinogram, pad_vector
from preprocessing.sinogram import build_sinograms, flip_delivered


def test_discover_patients_sorts_numerically(tmp_path):
    for name in ["P10", "P2", "P1"]:
        (tmp_path / name).mkdir()
    (tmp_path / "not_a_patient").mkdir()

    dirs = discover_patients(tmp_path)

    assert [d.name for d in dirs] == ["P1", "P2", "P10"]


def test_exclude_tomodirect_removes_only_listed_patients(tmp_path):
    for name in ["P1", "P6", "P25", "P32", "P40"]:
        (tmp_path / name).mkdir()

    dirs = discover_patients(tmp_path)
    remaining = exclude_tomodirect(dirs, {"P6", "P25", "P32"})

    assert sorted(d.name for d in remaining) == ["P1", "P40"]


def test_pad_sinogram_shape_and_values():
    image = np.ones((5, 3), dtype=np.float32)

    padded, mask = pad_sinogram(image, target_rows=8, pad_value=-1.0)

    assert padded.shape == (8, 3)
    assert np.all(padded[:5] == 1.0)
    assert np.all(padded[5:] == -1.0)
    assert list(mask) == [1, 1, 1, 1, 1, 0, 0, 0]


def test_pad_sinogram_raises_if_input_too_long():
    image = np.ones((10, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        pad_sinogram(image, target_rows=8, pad_value=-1.0)


def test_pad_vector_shape_and_values():
    vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    padded = pad_vector(vector, target_length=6, pad_value=-1.0)

    assert padded.shape == (6,)
    assert list(padded) == [1.0, 2.0, 3.0, -1.0, -1.0, -1.0]


def _synthetic_patients():
    # 2 metadata cols + "Proj"? build_sinograms strips first METADATA_COLUMNS(=3)
    # columns; construct a frame with exactly 3 leading metadata-like
    # columns followed by data columns.
    planned_df = pd.DataFrame(
        {
            "Proj": [1, 2],
            " Gantry": [10.0, 20.0],
            " Pos(mm)": [0.0, 5.0],
            "leaf1": [0.1, 0.2],
            "leaf2": [0.3, 0.4],
        }
    )
    delivered_df = pd.DataFrame(
        {
            "Proj": [1, 2],
            " Gantry": [10.0, 20.0],
            " Pos(mm)": [0.0, 5.0],
            "det1": [100.0, 200.0],
            "det2": [300.0, 400.0],
            "det3": [500.0, 600.0],
        }
    )
    return {"P1": {"planned": planned_df, "delivered": delivered_df}}


def test_build_sinograms_strips_metadata_columns():
    patients = _synthetic_patients()
    sinograms = build_sinograms(patients)

    assert sinograms["P1"]["planned"].shape == (2, 2)
    assert sinograms["P1"]["delivered"].shape == (2, 3)


def test_flip_delivered_reverses_columns():
    sinograms = {"P1": {"delivered": np.array([[1.0, 2.0, 3.0]])}}
    flip_delivered(sinograms)
    assert list(sinograms["P1"]["delivered"][0]) == [3.0, 2.0, 1.0]


def test_normalize_sinograms_produces_expected_ranges():
    sinograms = {
        "P1": {
            "planned": np.array([[0.5, 0.5]], dtype=np.float32),
            "delivered": np.array([[10.0, 20.0]], dtype=np.float32),
        },
        "P2": {
            "planned": np.array([[0.2, 0.8]], dtype=np.float32),
            "delivered": np.array([[5.0, 40.0]], dtype=np.float32),
        },
    }

    scale_factors, global_max = compute_scale_factors(sinograms)
    assert global_max == 40.0
    assert scale_factors["P1"]["patient_max"] == 20.0
    assert scale_factors["P2"]["patient_max"] == 40.0

    normalize_sinograms(sinograms, scale_factors, global_max)

    assert np.allclose(sinograms["P1"]["delivered_patient"], [[0.5, 1.0]])
    assert np.allclose(sinograms["P1"]["delivered_global"], [[0.25, 0.5]])
    assert sinograms["P1"]["delivered_log"].max() <= 1.0 + 1e-6


def test_extract_and_pad_projection_metadata():
    sinograms = {"P1": {}}
    patients = {
        "P1": {
            "planned": pd.DataFrame(
                {
                    "Proj": [1, 2, 3],
                    " Gantry": [0.0, 90.0, 180.0],
                    " Pos(mm)": [-1.0, 0.0, 1.0],
                }
            )
        }
    }

    extract_projection_metadata(sinograms, patients)

    assert list(sinograms["P1"]["projection_number"]) == [1, 2, 3]
    assert list(sinograms["P1"]["gantry_angle"]) == [0.0, 90.0, 180.0]

    pad_projection_metadata(sinograms, target_length=5, pad_value=-1.0)

    assert sinograms["P1"]["gantry_pad"].shape == (5,)
    assert list(sinograms["P1"]["gantry_pad"][3:]) == [-1.0, -1.0]
