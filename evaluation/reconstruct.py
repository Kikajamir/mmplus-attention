"""Whole-patient sliding-window reconstruction via overlap-averaging.

Note: this re-implements the same per-window metadata normalization as
`data.dataset.MultimodalDataset.__getitem__` (projection/max, gantry/360,
min-max position), matching the notebook's own duplication of that logic
between the training dataset and this reconstruction function rather than
factoring it out -- the two operate on different array types (torch
tensor vs. numpy, pre- vs. post-window-stacking) at slightly different
points in the pipeline, and unifying them risked a subtle behavior change
in a scientific fidelity-critical path.
"""

from pathlib import Path

import numpy as np
import torch

from configs.config import DEVICE, STRIDE, WINDOW_SIZE


def predict_patient(
    patient_file: Path,
    model: torch.nn.Module,
    device: torch.device = DEVICE,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct one patient's full delivered-detector prediction.

    Returns `(planned, target, prediction, coverage)`, all in the
    patient's true (unpadded) projection count. Overlapping window
    predictions are averaged via `prediction / counter`.
    """
    model.eval()

    data = np.load(patient_file, allow_pickle=True)

    planned = data["planned_norm"]
    target = data["delivered_patient"]
    projection = data["projection_number"]
    gantry = data["gantry_angle"]
    position = data["position_mm"]

    total_proj = planned.shape[0]
    detector_width = target.shape[1]

    prediction = np.zeros((total_proj, detector_width), dtype=np.float32)
    counter = np.zeros((total_proj, detector_width), dtype=np.float32)

    with torch.no_grad():
        starts = list(range(0, total_proj - window_size + 1, stride))
        final_start = total_proj - window_size
        if starts[-1] != final_start:
            starts.append(final_start)

        for start in starts:
            end = start + window_size

            planned_window = planned[start:end]
            planned_tensor = torch.from_numpy(planned_window).float()
            planned_tensor = planned_tensor.unsqueeze(0).unsqueeze(0).to(device)

            metadata = np.stack(
                [projection[start:end], gantry[start:end], position[start:end]],
                axis=1,
            ).astype(np.float32)

            metadata[:, 0] /= max(metadata[:, 0].max(), 1)
            metadata[:, 1] /= 360.0
            metadata[:, 2] = (metadata[:, 2] - metadata[:, 2].min()) / (
                metadata[:, 2].max() - metadata[:, 2].min() + 1e-8
            )

            metadata_tensor = torch.from_numpy(metadata).unsqueeze(0).to(device)

            pred = model(planned_tensor, metadata_tensor)
            pred = pred.squeeze().cpu().numpy()

            prediction[start:end] += pred
            counter[start:end] += 1

    coverage = counter.copy()
    prediction /= np.maximum(counter, 1)

    return planned, target, prediction, coverage
