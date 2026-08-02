"""Multimodal sliding-window dataset (planned sinogram + projection
metadata -> delivered detector sinogram).
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from configs.config import STRIDE, WINDOW_SIZE


class MultimodalDataset(Dataset):
    """Sliding-window samples over unpadded per-patient sequences.

    Each sample pairs a `window_size`-projection window of the planned
    sinogram and its per-projection metadata (projection number, gantry
    angle, couch position) with the corresponding delivered-detector
    window (patient-wise normalized).
    """

    def __init__(
        self,
        patient_files: list[Path],
        window_size: int = WINDOW_SIZE,
        stride: int = STRIDE,
    ) -> None:
        self.samples = []

        for patient_file in patient_files:
            data = np.load(patient_file, allow_pickle=True)

            planned = data["planned_norm"]
            target = data["delivered_patient"]
            projection = data["projection_number"]
            gantry = data["gantry_angle"]
            position = data["position_mm"]

            total_proj = planned.shape[0]

            if total_proj < window_size:
                continue

            starts = list(range(0, total_proj - window_size + 1, stride))
            final_start = total_proj - window_size
            if starts[-1] != final_start:
                starts.append(final_start)

            for start in starts:
                end = start + window_size

                metadata = np.stack(
                    [
                        projection[start:end],
                        gantry[start:end],
                        position[start:end],
                    ],
                    axis=1,
                )

                self.samples.append(
                    {
                        "planned": planned[start:end],
                        "metadata": metadata,
                        "target": target[start:end],
                        "patient": patient_file.stem,
                        "start": start,
                        "end": end,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        planned = torch.tensor(sample["planned"], dtype=torch.float32).unsqueeze(0)
        target = torch.tensor(sample["target"], dtype=torch.float32).unsqueeze(0)
        metadata = torch.tensor(sample["metadata"], dtype=torch.float32)

        metadata[:, 0] = metadata[:, 0] / metadata[:, 0].max().clamp(min=1)
        metadata[:, 1] = metadata[:, 1] / 360.0
        metadata[:, 2] = (metadata[:, 2] - metadata[:, 2].min()) / (
            metadata[:, 2].max() - metadata[:, 2].min() + 1e-8
        )

        return {
            "planned": planned,
            "metadata": metadata,
            "target": target,
            "patient": sample["patient"],
            "start": sample["start"],
            "end": sample["end"],
        }
