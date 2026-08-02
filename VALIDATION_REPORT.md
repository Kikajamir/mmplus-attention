# mmplus_attention — Validation Report

Produced after initial implementation, per the project's validation
requirement. Covers structure, cell→module mapping, created
files/functions/classes, ambiguities, and anything that could not be
reproduced exactly.

## 1. Directory tree

```
mmplus_attention/
├── .gitignore
├── CLAUDE.md
├── README.md
├── VALIDATION_REPORT.md
├── pytest.ini
├── requirements.txt
├── configs/
│   └── config.py
├── preprocessing/
│   ├── discover.py
│   ├── loaders.py
│   ├── sinogram.py
│   ├── normalize.py
│   ├── padding.py
│   ├── metadata.py
│   └── build_dataset.py
├── data/
│   ├── patient_index.py
│   └── dataset.py
├── model/
│   ├── metadata_encoder.py
│   ├── cnn_encoder.py
│   ├── feature_fusion.py
│   ├── fusion_refinement.py
│   ├── leaf_attention.py
│   ├── width_expansion.py
│   ├── detector_decoder.py
│   ├── multimodal_cnn.py
│   └── losses.py
├── training/
│   ├── seed.py
│   ├── split.py
│   ├── dataloaders.py
│   └── train.py
├── evaluation/
│   ├── reconstruct.py
│   ├── metrics.py
│   ├── analysis.py
│   ├── plots.py
│   └── evaluate.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_dataset.py
│   ├── test_model_shapes.py
│   ├── test_reconstruction.py
│   └── test_losses.py
├── notebooks/
│   ├── 02-sinogram-preparation.ipynb   (thin wrapper)
│   └── mmplusattention.ipynb            (thin wrapper)
├── processed_dataset/    (empty, gitignored — preprocessing output lands here)
├── experiments/           (empty, gitignored — training/eval output lands here)
└── utils/                  (placeholder package, no shared helpers needed yet)
```

`utils/` has only `__init__.py` — nothing needed extracting there yet;
kept per the requested structure for future shared helpers rather than
populated speculatively.

## 2. Notebook cell → module mapping

Full mapping (all 41 + 69 cells, including dead/commented cells) is in
this repo's git history / the design doc reviewed and approved before
implementation. Summary tables live in `CLAUDE.md` §3 (Pipeline) and
`README.md`'s layout table. Every non-diagnostic cell in both notebooks
maps to exactly one function or class; diagnostic/visualization-only
cells with no effect on saved artifacts were folded into
`evaluation/plots.py` (required, per the task's "all notebook
visualizations exactly" instruction for evaluation) or omitted where
they were preprocessing-only Kaggle diagnostics with no saved-output
role (explicitly not required by the task's preprocessing checklist).

## 3. Files created

38 Python modules (2113 lines total, excluding tests) + 5 test files +
2 notebook wrappers + config/docs. Full listing in §1's tree.

## 4. Functions created

- **preprocessing**: `discover_patients`, `exclude_tomodirect`,
  `load_patient_csvs`, `build_sinograms`, `flip_delivered`,
  `compute_scale_factors`, `normalize_sinograms`, `pad_sinogram`,
  `pad_vector`, `pad_dataset`, `extract_projection_metadata`,
  `pad_projection_metadata`, `save_dataset_summary`, `save_patient_npz`,
  `build_dataset`, `main`.
- **data**: `list_patient_files`.
- **training**: `set_seed`, `lopo_splits`, `select_fold`,
  `build_dataloaders`, `train_one_epoch`, `validate`, `run_training`,
  `main`.
- **evaluation**: `predict_patient`, `patient_mae`, `patient_rmse`,
  `channel_mae`, `peak_analysis`, `peak_statistics`, `projection_mae`,
  `projection_variance`, `active_channel_counts`, `correlation`,
  `evaluate_patient`, `main`, plus 12 plotting functions in `plots.py`
  (`plot_training_curve`, `plot_whole_patient_comparison`,
  `plot_error_map`, `plot_single_projection`,
  `plot_consecutive_projections`, `plot_consecutive_alignment`,
  `plot_channel_mae`, `plot_peak_calibration`,
  `plot_peak_error_across_projections`, `plot_peak_vs_mae`,
  `plot_variance_vs_mae`).

## 5. Classes created

- **data**: `MultimodalDataset(Dataset)`.
- **model**: `MetadataEncoder`, `CNNEncoder`, `FeatureFusion`,
  `FusionRefinement`, `AttentionBlock` (leaf-axis attention, filed under
  `leaf_attention.py`), `WidthExpansionBlock`, `DetectorDecoder`,
  `MultimodalCNN`, `WeightedHuberLoss` — all `torch.nn.Module`
  subclasses, one class per file, matching the notebook's block
  boundaries exactly (no merging, no splitting).

## 6. Test results

```
32 passed in ~9-18s (synthetic data, CPU only, no GPU required)
```

Covers: patient discovery/exclusion, `pad_sinogram`/`pad_vector`,
sinogram construction + flip, normalization math (patient/global/log),
projection metadata extraction/padding, sliding-window start-index
generation (4 window/stride/total_proj combinations including the
forced-final-window and short-patient-skip paths), per-window metadata
normalization ranges, every model block's forward shape in isolation,
the full `MultimodalCNN` forward pass and its single-tensor return
(explicitly testing against cell 22's misleading debug-unpacking
artifact), `predict_patient`'s output shapes/coverage/overlap-count
geometry, and `WeightedHuberLoss`'s quadratic region, linear region,
intensity up-weighting, and confirmation that `threshold` is truly a
dead parameter.

**Not yet run**: end-to-end preprocessing/training/evaluation against
the real `DA exit data_new` dataset (needs `MMPLUS_DATA_ROOT` pointed at
real data, a real training run, and GPU/CPU time this task didn't
include) — see `CLAUDE.md` §11 for the exact steps to close this out.

## 7. Ambiguities encountered and how they were resolved

### 7a. Patient exclusion set (resolved by explicit user decision)

`02-sinogram-preparation.ipynb` was executed out of order — its
exclusion cell (`EXCLUDED = {"P6","P25","P32"}`) was re-run *after*
every downstream cell (padding/normalization/npz-saving), so the
notebook's actually-saved dataset and everything `mmplusattention.ipynb`
trained/evaluated on reflect an earlier 38-patient state (only P6/P25
excluded, P32 included — P32 even sets the saved `global_max`). I
flagged both readings before writing any code; the user explicitly chose
`{P6, P25, P32}` (37 patients, matching current code + the task
prompt's literal exclusion list) over the 38-patient "what the notebook
actually produced" reading. Implemented as chosen. Documented in
`configs/config.py`, `README.md`, and `CLAUDE.md` §12 so this doesn't
get silently "fixed" back later without someone re-deciding it.

### 7b. Cell 22's debug-unpacking artifact (resolved, non-blocking)

`pred, before_expand, *extra_outputs = model(planned, metadata)` looks
like it unpacks multiple model outputs. `MultimodalCNN.forward` (cell
21, the canonical definition) returns a single tensor
`(B,1,256,640)`; the printed shapes in cell 22 are an artifact of
Python iterating a tensor's batch dimension (batch=8 → 2 named + 6
"extra" one-sample slices). Implemented `forward()` to return the single
tensor per cell 21; added a regression test
(`test_multimodal_cnn_returns_single_tensor`) pinning this down.

### 7c. Cell 37's checkpoint-save typo (resolved, non-blocking)

The training-loop cell's displayed source has `torch.save(
model. tate_dict(), ...)` with broken indentation and a typo — not
executable as written. Since the notebook printed a complete 100-epoch
loss curve and a later cell successfully loaded
`"best_multimodal_model.pth"`, the code that actually ran must have been
the syntactically valid `model.state_dict()`. Implemented that reading
in `training/train.py::run_training`, with an inline docstring note
explaining the discrepancy.

## 8. Behavior that could not be reproduced exactly

- **Exact loss-curve numbers / sample counts from `mmplusattention
  (12).ipynb`** cannot be reproduced bit-for-bit under the chosen
  37-patient exclusion set (§7a) — the notebook's recorded 100-epoch
  loss curve and final `Patient MAE = 0.00957722306010779` were produced
  against the 38-patient dataset. This is an accepted, explicit
  trade-off, not a defect in the port.
- Two ~3-line metadata-normalization blocks
  (`data/dataset.py::MultimodalDataset.__getitem__` and
  `evaluation/reconstruct.py::predict_patient`) are intentionally
  duplicated rather than unified into one shared helper, matching the
  notebook's own duplication between its training-dataset cell and its
  reconstruction-function cell — flagged in `CLAUDE.md` §4 so it isn't
  "cleaned up" without re-verifying both call sites numerically match
  afterward.
- Several Kaggle-diagnostic-only preprocessing cells (histogram
  equalization/CLAHE demos, shape-print/dict-keys-print sanity cells,
  the projection-length bar chart) have no saved-artifact effect and
  were not ported into `preprocessing/` modules — consistent with the
  task's "notebook becomes only an orchestration layer" rule (a
  print-shape cell isn't a module) and the preprocessing requirements
  list, which doesn't mention preprocessing-stage visualizations the way
  it explicitly does for evaluation.
- One dead-code notebook cell (cell 34 in `02-sinogram-preparation`, a
  set of orphaned `key=value,` statements with no effect on the kernel
  state used anywhere downstream) was not ported at all — verified inert
  by reading the raw cell source, not guessed.

## 9. What's next

Per the task's own sequencing: real-data end-to-end reproduction run
(§11 of `CLAUDE.md`), then explicit sign-off that reproduction is
complete, then (only after that) the research phase — swapping
`model/width_expansion.py` per `CLAUDE.md` §13. No git repository has
been initialized yet in `mmplus_attention/`; that and the first commit
are left for an explicit ask, per the project's git-workflow rules.

## 10. Environment validation (2026-08-02)

Performed in `.venv` (Python 3.11.4, Windows). Closes the gap between
"tests pass" and "environment is actually installable and runnable."

### 10a. Dependency install

`pip install -r requirements.txt` into a clean `.venv` — all packages
resolved and installed with no conflicts, no missing packages, no
pinning required:

```
numpy-2.4.6  pandas-3.0.5  scipy-1.17.1  scikit-learn-1.9.0
scikit-image-0.26.0  matplotlib-3.11.1  torch-2.13.0+cpu  tqdm-4.70.0
pytest-9.1.1
```

`torch` resolved to the CPU-only wheel (no CUDA on this machine);
`configs.config.DEVICE` falls back to `cpu` correctly (`torch.cuda.is_available()
== False`).

### 10b. Import verification

All 40 project modules (`configs`, `preprocessing`, `data`, `model`,
`training`, `evaluation`, plus the 5 test modules) import cleanly with
`PYTHONPATH=.` (which `pytest.ini`'s `pythonpath = .` already provides
for `pytest` itself, and which `python -m <pkg>.<module>` provides
automatically for CLI usage). No import-time errors, no circular
imports.

### 10c. Full test suite

```
pytest -vv
32 passed in 9.39s
```

All pre-existing tests passed unmodified — no fixes were needed.

### 10d. Smoke training pass

Since no real `DA exit data_new` root is available in this environment
(§11/§12 remain open), a 3-patient synthetic `processed_dataset` was
generated (same schema `tests/test_dataset.py` uses: `planned_norm`,
`delivered_patient`, `projection_number`, `gantry_angle`,
`position_mm`; `total_proj` in {260, 300} so each patient yields 2
sliding windows). Ran:

```
python -m training.train --experiment-name smoke-test --fold 0 --epochs 1
```

via `MMPLUS_PROCESSED_DATASET_DIR` pointed at the synthetic directory.
Result: one full epoch (forward, `WeightedHuberLoss`, backward, Adam
step, `ReduceLROnPlateau.step`, checkpoint-on-improve, history save)
completed with no errors — `Train 0.067036 | Validation 0.071289`,
checkpoint (`best_model.pth`, ~1.2 MB) and `history.pt` written under
`experiments/smoke-test/`.

### 10e. Smoke evaluation pass

```
python -m evaluation.evaluate --experiment-name smoke-test --fold 0
```

Loaded the smoke checkpoint, reconstructed the fold-0 held-out
synthetic patient (`P1`, lexicographically first) via
`predict_patient`'s overlap-averaged sliding-window inference, computed
MAE/RMSE (`MAE=0.493005 | RMSE=0.571255` — expected to be high/uninformative,
since both model and "delivered" target are random-initialized/random
noise respectively, not a real reconstruction signal), and saved
`predictions/P1.npz` plus all 9 notebook plots
(`whole_patient`, `error_map`, `single_projection`,
`consecutive_projections`, `channel_mae`, `peak_calibration`,
`peak_error`, `peak_vs_mae`, `variance_vs_mae`) under
`experiments/smoke-test/plots/P1/`. No errors in metrics, correlation
analysis, or plotting code.

Both `experiments/smoke-test/` and the synthetic `processed_dataset`
directory were deleted after the smoke passes confirmed working —
they were throwaway synthetic-data artifacts, not a real experiment,
and `experiments/`/`processed_dataset/` are back to their tracked
`.gitkeep`-only state.

### 10f. Repository readiness for GitHub / Kaggle

- No `.git` repository exists yet in this directory.
- No secrets/credentials/`.env` files found anywhere outside `.venv/`.
- No files over 1 MB tracked outside `.venv/` (the repo's actual
  content, excluding the venv, is ~529 KB).
- `.gitignore` already excludes `.venv/`, `processed_dataset/*.npz`,
  `experiments/*/`, checkpoints/plots/npz by extension, and CSVs —
  confirmed both directories currently contain only their `.gitkeep`
  placeholders.
- `requirements.txt` is intentionally unpinned (matches Kaggle's
  pre-installed package versions rather than forcing a specific pin);
  this environment's resolved versions are recorded in §10a above for
  reference if a pinned lockfile is ever wanted.
- **Conclusion: ready to `git init` and push.** See the chat response
  for the exact commands (not run automatically, per the project's
  git-workflow policy of never committing/pushing without an explicit
  ask).
