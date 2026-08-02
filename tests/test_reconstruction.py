import numpy as np
import torch

from evaluation.reconstruct import predict_patient
from model.multimodal_cnn import MultimodalCNN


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


def test_predict_patient_output_shapes(tmp_path):
    patient_file = tmp_path / "P1.npz"
    total_proj = 400
    _write_synthetic_patient(patient_file, total_proj)

    model = MultimodalCNN()
    model.eval()

    planned, target, prediction, coverage = predict_patient(
        patient_file, model, device=torch.device("cpu"), window_size=256, stride=128
    )

    assert planned.shape == (total_proj, 64)
    assert target.shape == (total_proj, 640)
    assert prediction.shape == (total_proj, 640)
    assert coverage.shape == (total_proj, 640)


def test_predict_patient_full_coverage(tmp_path):
    # windows: [0,256),[128,384),[144,400) for total_proj=400 -- every
    # projection must be covered by at least one window.
    patient_file = tmp_path / "P1.npz"
    total_proj = 400
    _write_synthetic_patient(patient_file, total_proj)

    model = MultimodalCNN()
    model.eval()

    _, _, _, coverage = predict_patient(
        patient_file, model, device=torch.device("cpu"), window_size=256, stride=128
    )

    assert np.all(coverage[:, 0] > 0)


def test_predict_patient_overlap_counts_match_window_geometry(tmp_path):
    patient_file = tmp_path / "P1.npz"
    total_proj = 400
    _write_synthetic_patient(patient_file, total_proj)

    model = MultimodalCNN()
    model.eval()

    _, _, _, coverage = predict_patient(
        patient_file, model, device=torch.device("cpu"), window_size=256, stride=128
    )

    # Windows start at 0, 128, 144 (forced final window). Row 0 is only
    # covered by the first window; row 200 falls in all three.
    assert coverage[0, 0] == 1
    assert coverage[200, 0] == 3
