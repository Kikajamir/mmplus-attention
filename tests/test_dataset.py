import numpy as np
import pytest

from data.dataset import MultimodalDataset


def _write_synthetic_patient(path, total_proj, leaves=64, detector=640):
    rng = np.random.default_rng(0)
    np.savez(
        path,
        planned_norm=rng.random((total_proj, leaves)).astype(np.float32),
        delivered_patient=rng.random((total_proj, detector)).astype(np.float32),
        projection_number=np.arange(total_proj, dtype=np.int32),
        gantry_angle=np.linspace(0, 360, total_proj, dtype=np.float32),
        position_mm=np.linspace(-10, 10, total_proj, dtype=np.float32),
    )


@pytest.mark.parametrize(
    "total_proj,window,stride,expected_starts",
    [
        (256, 256, 128, [0]),
        (384, 256, 128, [0, 128]),
        (400, 256, 128, [0, 128, 144]),  # forced final window
        (512, 256, 128, [0, 128, 256]),
    ],
)
def test_sliding_window_starts(tmp_path, total_proj, window, stride, expected_starts):
    patient_file = tmp_path / "P1.npz"
    _write_synthetic_patient(patient_file, total_proj)

    dataset = MultimodalDataset([patient_file], window_size=window, stride=stride)

    starts = sorted({s["start"] for s in dataset.samples})
    assert starts == expected_starts
    assert len(dataset) == len(expected_starts)


def test_patients_shorter_than_window_are_skipped(tmp_path):
    patient_file = tmp_path / "P1.npz"
    _write_synthetic_patient(patient_file, total_proj=100)

    dataset = MultimodalDataset([patient_file], window_size=256, stride=128)

    assert len(dataset) == 0


def test_getitem_shapes_and_metadata_normalization(tmp_path):
    patient_file = tmp_path / "P1.npz"
    _write_synthetic_patient(patient_file, total_proj=256)

    dataset = MultimodalDataset([patient_file], window_size=256, stride=128)
    sample = dataset[0]

    assert sample["planned"].shape == (1, 256, 64)
    assert sample["target"].shape == (1, 256, 640)
    assert sample["metadata"].shape == (256, 3)

    metadata = sample["metadata"]
    # projection_number/max, gantry/360, min-max position -> all in [0,1]
    assert metadata[:, 0].max() <= 1.0 + 1e-6
    assert metadata[:, 0].min() >= 0.0
    assert metadata[:, 1].max() <= 1.0 + 1e-6
    assert abs(metadata[:, 2].min().item()) < 1e-5
    assert abs(metadata[:, 2].max().item() - 1.0) < 1e-5
