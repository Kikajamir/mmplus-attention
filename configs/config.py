"""
Central configuration for the mmplus_attention project.

Every constant here was taken verbatim from the two source notebooks
(`02-sinogram-preparation.ipynb` for preprocessing, `mmplusattention.ipynb`
for dataset / model / training / evaluation). Nothing was tuned or changed.

NOTE on EXCLUDED_PATIENTS: `02-sinogram-preparation.ipynb` was executed out
of order. The patient-exclusion cell (`EXCLUDED = {"P6", "P25", "P32"}`) was
re-run *after* every downstream cell (padding, normalization, npz saving),
so the notebook's actually-saved `processed_dataset/*.npz` files and
everything `mmplusattention.ipynb` trained/evaluated on reflect an earlier
state that excluded only P6/P25 (38 patients, P32 included -- P32 is even
the patient that sets the saved `global_max` constant). This repo instead
follows the *current* code and the explicit TomoDirect exclusion list
{P6, P25, P32} (37 patients) per an explicit decision -- so numbers here
(fold counts, sample counts, loss curve) will not numerically match the
39-cell notebook's printed output, even though the pipeline logic is
otherwise identical.
"""

import os
from pathlib import Path

import torch

# =====================================================================
# Preprocessing (from 02-sinogram-preparation.ipynb)
# =====================================================================

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
# MMPLUS_DATA_ROOT overrides this for local development so the Kaggle
# input path below (the notebook's original path) never has to be edited
# to run locally.
DATA_ROOT = Path(
    os.environ.get(
        "MMPLUS_DATA_ROOT",
        "/kaggle/input/datasets/kikajamir/newdata/DA exit data_new",
    )
)

PROCESSED_DATASET_DIR = Path(
    os.environ.get(
        "MMPLUS_PROCESSED_DATASET_DIR",
        str(Path(__file__).resolve().parent.parent / "processed_dataset"),
    )
)

# ---------------------------------------------------------------------
# Patient exclusion
# ---------------------------------------------------------------------
# TomoDirect patients, out of scope for this Helical-only study.
EXCLUDED_PATIENTS = {"P6", "P25", "P32"}

# ---------------------------------------------------------------------
# CSV column names (literal, including leading spaces from source data)
# ---------------------------------------------------------------------
COL_GANTRY = " Gantry"
COL_POSITION = " Pos(mm)"
COL_PROJECTION = "Proj"

# ---------------------------------------------------------------------
# Sinogram construction
# ---------------------------------------------------------------------
# planned.csv / D1.csv rows carry 3 leading metadata columns before the
# leaf/detector channel columns begin.
METADATA_COLUMNS = 3

# ---------------------------------------------------------------------
# Padding (projection-dimension padding for storage; NOT used by the
# training pipeline, which operates on unpadded per-patient sequences --
# see data/dataset.py)
# ---------------------------------------------------------------------
TARGET_PROJECTIONS = 4096
PAD_VALUE = -1.0

# =====================================================================
# Dataset / Model / Training / Evaluation (from mmplusattention.ipynb)
# =====================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42

# ---------------------------------------------------------------------
# Sliding window (dataset construction, training AND evaluation --
# the notebook uses the same window/stride for both, unlike tomoqa)
# ---------------------------------------------------------------------
WINDOW_SIZE = 256
STRIDE = 128

# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
BATCH_SIZE = 8
NUM_WORKERS = 2

LEARNING_RATE = 1e-3
EPOCHS = 100

# ---------------------------------------------------------------------
# Leave-One-Patient-Out split
# ---------------------------------------------------------------------
# The notebook builds all LOPO folds via sklearn's LeaveOneOut but only
# ever trains fold 0 (test patient = first file in the lexicographically
# sorted patient-file listing). FOLD selects which held-out patient to
# use; the split-generation logic itself remains generic over all folds.
FOLD = 0

# ---------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------
NUM_LEAVES = 64
NUM_DETECTOR_CHANNELS = 640
NUM_METADATA_FEATURES = 3

METADATA_HIDDEN_DIM = 16
METADATA_OUT_DIM = 32

CNN_ENCODER_CHANNELS = (16, 32)
FUSION_REFINEMENT_CHANNELS = 64
ATTENTION_HEADS = 8
CHANNEL_EXPAND_OUT = 128
DETECTOR_DECODER_CHANNELS = (64, 32)

# ---------------------------------------------------------------------
# Loss (Continuous Intensity Weighted Huber Loss)
# ---------------------------------------------------------------------
# `threshold` is accepted by WeightedHuberLoss for fidelity with the
# notebook's constructor signature but is never read inside forward() --
# preserved as a dead parameter rather than silently dropped.
LOSS_DELTA = 0.05
LOSS_HIGH_WEIGHT = 5.0
LOSS_THRESHOLD = 0.05

# ---------------------------------------------------------------------
# Optimizer / scheduler
# ---------------------------------------------------------------------
SCHEDULER_MODE = "min"
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 5

# ---------------------------------------------------------------------
# Checkpoints / experiment outputs
# ---------------------------------------------------------------------
EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent / "experiments"
CHECKPOINT_FILENAME = "best_model.pth"
HISTORY_FILENAME = "history.pt"
