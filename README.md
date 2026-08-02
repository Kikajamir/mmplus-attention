# mmplus_attention

Multimodal Attention CNN for TomoTherapy delivered-detector sinogram
prediction from planned fluence + per-projection delivery metadata
(gantry angle, couch position, projection number).

This project is a modular extraction of two original Kaggle notebooks:

- `02-sinogram-preparation.ipynb` — preprocesses raw TomoTherapy CSV
  exports into `processed_dataset/*.npz` + `dataset_summary.csv`.
- `mmplusattention.ipynb` — trains and evaluates a multimodal CNN
  (image encoder + metadata encoder + fusion + leaf-attention + width
  expansion + detector decoder) on that dataset, LOPO-style.

The notebooks under `notebooks/` are kept as thin wrappers around the
package below; no algorithm, tensor shape, or training behavior was
changed during extraction (see **Notes on behavior preservation** for
the one deliberate exception, and `CLAUDE.md` for the full picture).

This repository is independent from `tomoqa` (the earlier Attention
Residual U-Net / residual-learning project) — different architecture,
different task framing (direct prediction, not residual learning),
different dataset schema.

## Project layout

```
configs/
  config.py             All constants shared across the project (paths,
                         exclusion set, window/stride, model, loss,
                         training, checkpoint naming).
preprocessing/
  discover.py            Patient discovery + TomoDirect exclusion.
  loaders.py              CSV loading (planned/machine/delivered).
  sinogram.py              Planned/delivered array construction + flip.
  normalize.py              Scale factors + 3 normalization variants.
  padding.py                 pad_sinogram / pad_vector (storage only).
  metadata.py                 Gantry/position/projection extraction + pad.
  build_dataset.py             Orchestrates + saves *.npz + summary csv.
data/
  patient_index.py       Sorted glob of processed .npz files.
  dataset.py               MultimodalDataset (sliding-window samples).
model/
  metadata_encoder.py    MetadataEncoder
  cnn_encoder.py           CNNEncoder
  feature_fusion.py         FeatureFusion
  fusion_refinement.py       FusionRefinement
  leaf_attention.py           AttentionBlock (leaf-axis self-attention)
  width_expansion.py           WidthExpansionBlock -- swap point for
                               future geometry experiments, see CLAUDE.md
  detector_decoder.py           DetectorDecoder
  multimodal_cnn.py              MultimodalCNN (assembles all of the above)
  losses.py                      WeightedHuberLoss
training/
  seed.py                Deterministic seeding.
  split.py                 LOPO split generation + fold selection.
  dataloaders.py             DataLoader construction.
  train.py                     train_one_epoch, validate, run_training.
evaluation/
  reconstruct.py          predict_patient (sliding-window averaging).
  metrics.py                MAE/RMSE, per-channel MAE.
  analysis.py                 Peak calibration + correlation analysis.
  plots.py                      Every notebook visualization.
  evaluate.py                    Orchestration: load ckpt, run, save.
tests/                  Synthetic-data unit tests, no GPU/real data.
notebooks/              Thin wrappers -> the package above.
processed_dataset/      preprocessing output (.npz files, gitignored).
experiments/            Per-experiment checkpoints/history/predictions.
```

## Setup

```bash
pip install -r requirements.txt
```

Paths default to the original Kaggle locations; override locally with
environment variables instead of editing `configs/config.py`:

```bash
export MMPLUS_DATA_ROOT="/path/to/DA exit data_new"
export MMPLUS_PROCESSED_DATASET_DIR="/path/to/processed_dataset"
```

## 1. Preprocessing

```bash
python -m preprocessing.build_dataset
```

or from Python:

```python
from preprocessing.build_dataset import build_dataset
summary = build_dataset()
```

Discovers patients under `DATA_ROOT`, excludes TomoDirect patients
(`EXCLUDED_PATIENTS` in `configs/config.py`), loads `planned.csv` /
`F1.csv` / `D1.csv`, builds planned/delivered sinograms, flips
delivered left-right, computes patient-wise + global scale factors,
normalizes (patient-wise / global / log), pads to a fixed 4096-projection
length for storage, extracts + pads per-projection metadata, and writes
one compressed `.npz` per patient plus `dataset_summary.csv`.

## 2. Training

```bash
python -m training.train --experiment-name baseline
```

or from Python:

```python
from training.train import main
main()
```

Builds the Leave-One-Patient-Out split (`FOLD` in `configs/config.py`
selects which patient is held out; default `0`), sliding-window
datasets (`WINDOW_SIZE=256`/`STRIDE=128`, unpadded per-patient
sequences), the `MultimodalCNN`, `WeightedHuberLoss`, Adam optimizer,
and `ReduceLROnPlateau` scheduler, then trains for `EPOCHS=100`,
checkpointing on every validation-loss improvement to
`experiments/<experiment-name>/checkpoints/best_model.pth` and saving
the full loss history to `experiments/<experiment-name>/history.pt`.

## 3. Evaluation

```bash
python -m evaluation.evaluate --experiment-name baseline
```

Loads the best checkpoint, reconstructs the held-out patient's full
sinogram via overlapping sliding-window inference (same window/stride
as training, overlap-averaged), computes MAE/RMSE/per-channel-MAE/peak
calibration/correlation analyses, and saves
`experiments/<experiment-name>/predictions/<patient>.npz` plus every
notebook plot under `experiments/<experiment-name>/plots/<patient>/`.

## Tests

```bash
pytest
```

Covers: patient discovery/exclusion, padding helpers, sinogram/metadata
construction, normalization math, sliding-window start-index generation
(including the short-patient skip and forced-final-window paths),
per-window metadata normalization, every model block's forward shape,
the full `MultimodalCNN` forward pass, `predict_patient`'s
overlap-averaging/coverage counting, and `WeightedHuberLoss`'s
quadratic/linear regions and intensity weighting — all against small
synthetic data, never real patient files or a GPU.

## Notes on behavior preservation

- **Patient exclusion set**: `EXCLUDED_PATIENTS = {"P6", "P25", "P32"}`
  (37 patients). The source notebook was executed out of order — its
  patient-exclusion cell was re-run *after* every downstream cell, so
  the notebook's actually-saved `processed_dataset/*.npz` files and
  everything `mmplusattention.ipynb` trained/evaluated on reflect an
  earlier state that excluded only P6/P25 (38 patients, P32 included).
  This repo follows the current code + explicit TomoDirect list instead,
  per an explicit decision — so exact sample counts and the recorded
  loss curve/MAE numbers from the notebook won't reproduce bit-for-bit,
  even though every formula and architectural choice does. See
  `CLAUDE.md` for the full writeup.
- The training notebook's checkpoint-save line has a literal typo
  (`model. tate_dict()`, broken indentation) that cannot execute as
  written — the code here implements the only sane reading
  (`model.state_dict()`), since the printed 100-epoch loss curve in the
  notebook could only have been produced by that.
- `WeightedHuberLoss.threshold` is accepted for fidelity with the
  notebook's constructor signature but is never consulted inside
  `forward()` — a dead parameter there, preserved as-is.
- Preprocessing's padded fields (`planned_pad`, `patient_pad`,
  `global_pad`, `log_pad`, `projection_mask`) are computed and saved
  into every `.npz` (matching the notebook), but the training/dataset
  code never reads them — it operates on the unpadded per-patient
  arrays directly, exactly as `mmplusattention.ipynb` does.
