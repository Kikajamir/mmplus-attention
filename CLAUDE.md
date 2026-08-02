# CLAUDE.md — mmplus_attention

Guidance for Claude Code sessions in this repo. This is an M.Tech
research codebase for TomoTherapy detector sinogram prediction via a
multimodal (image + delivery metadata) attention CNN. Correctness and
reproducibility of a scientific result matter more here than in a
typical app repo — treat changes accordingly.

This repository is **independent from `tomoqa`** (the earlier Attention
Residual U-Net / residual-learning project living alongside it under
`APCC/`). Do not import from or modify `tomoqa`. The two projects share
a research lineage (same PSQA dataset family, same author) but different
architectures, different task framing, and different dataset schemas —
treat any resemblance as coincidental unless a task explicitly asks you
to port something across.

## 1. Project objective

Predict the TomoTherapy delivered-detector sinogram directly (not via
residual learning) from:
- the planned leaf-open-time (LOT) sinogram, shape `(window, 64)`, and
- per-projection delivery metadata: projection number, gantry angle,
  couch position, shape `(window, 3)`.

Output: predicted delivered-detector sinogram, shape `(window, 640)`,
in patient-wise-normalized `[0, 1]` space (no residual, no
denormalization back to raw detector counts anywhere in the pipeline).

**First milestone (in progress): 100% reproduction of the two source
notebooks.** `02-sinogram-preparation.ipynb` (preprocessing) and
`mmplusattention.ipynb` (dataset/model/training/evaluation) are ground
truth. Every module here is a direct, cell-by-cell port — see §3
Pipeline and the design document in this repo's git history for the
full cell → module mapping. Do not "improve," redesign, or generalize
anything until reproduction is confirmed and you've been explicitly
asked to move into the research phase (§13).

**Research question (post-reproduction, do not start early):** *Can
deterministic imaging geometry replace learned geometric expansion?*
Specifically: can `model/width_expansion.py`'s learned
`Linear(64 → 640)` be replaced by a physics-based common-coordinate
projection (or a hybrid) without touching anything else in the model?
See §13 Research hypotheses.

## 2. Directory structure

```
configs/config.py        All shared constants (paths, exclusion set,
                          window/stride, model dims, loss hyperparams,
                          training, checkpoint naming). Frozen unless
                          explicitly asked to change (§8).
preprocessing/            Raw CSVs -> processed_dataset/*.npz.
data/                     patient_index.py, dataset.py (MultimodalDataset).
model/                    One file per block (see README's layout table).
                          width_expansion.py is the ONLY block future
                          experiments replace.
training/                 seed, split (LOPO), dataloaders, train loop.
evaluation/                reconstruct, metrics, analysis, plots, orchestration.
tests/                    Synthetic-data unit tests, no GPU/real data.
notebooks/                Thin wrappers -> the package (orchestration only).
processed_dataset/        preprocessing .npz output (gitignored).
experiments/<name>/        Per-experiment checkpoints/history/predictions/plots.
```

`README.md` has full run instructions (CLI + Python usage per stage).

## 3. Pipeline

### 3a. Data flow

```
raw CSVs (planned.csv, F1.csv, D1.csv per patient)
  -> preprocessing.discover        (patient dirs, exclude P6/P25/P32)
  -> preprocessing.loaders          (pd.read_csv per patient)
  -> preprocessing.sinogram          (strip 3 metadata cols -> planned/delivered arrays; flip delivered)
  -> preprocessing.normalize          (patient-wise max, global max; 3 normalization variants)
  -> preprocessing.padding             (4096-row padding, STORAGE ONLY -- unused downstream)
  -> preprocessing.metadata             (gantry/position/projection extraction + padding)
  -> preprocessing.build_dataset          (orchestrates, writes processed_dataset/*.npz)
       |
       v
data.patient_index               (sorted glob -- LEXICOGRAPHIC, not numeric)
  -> training.split                (sklearn LeaveOneOut -> FOLD selects one held-out patient)
  -> data.dataset.MultimodalDataset  (sliding window over UNPADDED planned_norm/delivered_patient,
                                       skip patients shorter than WINDOW_SIZE, forced final window)
       |
       v
model.multimodal_cnn.MultimodalCNN -> training.train -> evaluation.evaluate
```

### 3b. Model flow

```
planned (B,1,256,64) ──► CNNEncoder ──────────────────► (B,32,256,64) ─┐
metadata (B,256,3)   ──► MetadataEncoder ─► (B,256,32) ─┐              │
                                                         ▼              ▼
                                    FeatureFusion(image, meta) ──► (B,64,256,64)
                                                         │
                                             FusionRefinement ──► (B,64,256,64)
                                                         │
                                   AttentionBlock(ch=64, leaf axis) ──► (B,64,256,64)
                                                         │
                                    channel_expand: Conv 64→128,BN,ReLU ──► (B,128,256,64)
                                                         │
                                    WidthExpansionBlock: Linear(64→640) ──► (B,128,256,640)
                                                         │
                                             DetectorDecoder ──► (B,1,256,640)
```

`AttentionBlock` (in `leaf_attention.py`) is leaf-axis self-attention —
per-projection-row `MultiheadAttention` over the 64 leaves, batched over
`B * window`. Not projection-axis attention; don't assume otherwise when
extending it.

### 3c. Training flow

Seed 42 (deterministic cudnn) → LOPO split, `FOLD` from config (default
0) → `MultimodalDataset` train/test → `DataLoader`s (`BATCH_SIZE=8`,
`NUM_WORKERS=2`) → `Adam(lr=1e-3)` + `ReduceLROnPlateau(factor=0.5,
patience=5)` + `WeightedHuberLoss(delta=0.05, high_weight=5.0)` →
`EPOCHS=100`, checkpoint on every val-loss improvement, full history
saved at the end.

### 3d. Evaluation flow

Load best checkpoint → `predict_patient` (same window/stride as
training, overlap-averaged reconstruction in the patient's true,
unpadded projection count) → MAE/RMSE/per-channel-MAE, peak calibration,
three correlation analyses (peak vs. MAE, variance vs. MAE, active-
channel-count vs. MAE) → every notebook plot saved under
`experiments/<name>/plots/<patient>/`.

## 4. Coding conventions

- Match existing style: minimal comments, docstrings on every class
  describing structure and any non-obvious *why* (see `model/*.py` for
  the tone to match).
- Type hints everywhere; logging (not `print`) in library code —
  notebooks/CLI entry points may still print for interactive use.
- Every constant lives in `configs/config.py`; no magic numbers inline.
- One responsibility per module/class; short functions. The `model/`
  package's one-file-per-block layout exists specifically so future
  experiments touch exactly one file (`width_expansion.py`) — do not
  collapse blocks together "for simplicity."
- The two known, deliberate exceptions to "no duplicated code":
  `data/dataset.py`'s and `evaluation/reconstruct.py`'s per-window
  metadata normalization are near-identical ~3-line blocks, kept
  separate because they operate on different array types (torch tensor
  mid-`__getitem__` vs. numpy pre-window-stacking) at different pipeline
  points — unifying them risked a subtle behavior change in a fidelity-
  critical path. Don't "clean this up" without re-verifying both call
  sites numerically match afterward.

## 5. Scientific constraints — do not change without explicit approval

- **Patient exclusion set**: `EXCLUDED_PATIENTS = {"P6", "P25", "P32"}`
  in `configs/config.py`. See §12 Known limitations for the full story
  of why this doesn't numerically match the source notebook's actual
  saved outputs — it's a deliberate, explicit decision, not an oversight.
- **Window/stride**: `WINDOW_SIZE=256`/`STRIDE=128`, used identically
  for training AND evaluation/reconstruction — unlike `tomoqa`, this
  notebook does NOT use a finer stride at test time. Don't introduce one.
- **No residual learning.** The model predicts the delivered-detector
  sinogram directly, in patient-wise-normalized space. Don't reintroduce
  `delivered - planned` framing from the `tomoqa` project.
- **No common-coordinate projection** in the reproduction phase — that's
  the *research* direction (§13), gated behind explicit approval to
  start it, and even then it only ever replaces `width_expansion.py`.
- **Loss hyperparameters** (`LOSS_DELTA=0.05`, `LOSS_HIGH_WEIGHT=5.0`,
  `LOSS_THRESHOLD=0.05`, the last one a documented dead parameter) —
  changing any of these needs an explicit ask + a documented reason.
- **`Linear` sort order** in `data/patient_index.py` — the notebook uses
  Python's default lexicographic `sorted()` on filenames, not numeric
  patient-ID order. This changes which patient is `FOLD=0`'s held-out
  patient. Don't "fix" this to numeric sort.
- Preprocessing geometry/normalization (patient-wise max, global max,
  log+minmax, the 4096-row storage padding) is physics/data-format, not
  style — do not touch without explicit approval.

## 6. Testing strategy

- Run `pytest` after every modification.
- All tests must pass, or you must explicitly explain why a specific
  test is intentionally failing (with scientific justification).
- New tests follow the existing pattern: plain shape/value assertions
  against small synthetic tensors/arrays/npz files (via `tmp_path`), no
  mocking frameworks, no real patient data, no GPU requirement.
- If a test contradicts a documented production assumption (§5), prefer
  fixing the test over changing production code — unless you find an
  actual regression vs. the documented notebook behavior.

## 7. Git workflow / branch strategy

- `main` holds the reproduction-verified baseline once §1's first
  milestone is met. Do not merge experimental changes to `main`.
- Every research experiment (§13) gets its own branch:
  `exp/<short-description>` (e.g. `exp/common-coordinate-width`,
  `exp/hybrid-width-refinement`). Branch from `main`, never from another
  experiment branch, so experiments stay independently comparable.
- Only `width_expansion.py` (and its direct test file) should differ
  between an experiment branch and `main` — if a diff touches anything
  else, that's a signal the experiment has scope-crept; stop and confirm
  with the user before continuing.

## 8. Commit messages

Follow the same convention as `tomoqa`: imperative, present tense,
state *why* over *what* where non-obvious. For experiment commits,
prefix with the experiment's scope, e.g.:

```
exp(width-expansion): replace learned Linear(64,640) with common-coordinate projection

Physics-based detector-to-leaf geometric mapping replaces the learned
projection, per the research question in CLAUDE.md §1. Every other
block unchanged.
```

## 9. Experiment strategy

### How to add a new experiment

1. Branch from `main`: `git checkout -b exp/<short-description>`.
2. Modify **only** `model/width_expansion.py`'s `WidthExpansionBlock`
   (same constructor signature: `(input_width, output_width)`, same
   forward signature: takes `(B, C, window, leaves)` returns
   `(B, C, window, detector)`) — everything upstream/downstream
   (`channel_expand`, `DetectorDecoder`, the fusion/attention stack)
   must keep working unmodified.
3. Add any new hyperparameters to `configs/config.py` under a clearly
   labeled `# Experiment: <name>` section (mirroring `tomoqa`'s ablation
   config sections) — never hardcode inline.
4. Add/update `tests/test_model_shapes.py` coverage for the new block in
   isolation (same synthetic-tensor pattern as the existing test).
5. Train with a **new** `--experiment-name` (§ below) so the baseline
   checkpoint is never overwritten.
6. Run the full evaluation pipeline and compare against baseline (§
   below) before concluding anything.

### How to name experiment folders / checkpoints

`experiments/<experiment-name>/` where `<experiment-name>` is a short
kebab-case slug matching the branch name minus the `exp/` prefix (e.g.
branch `exp/common-coordinate-width` → `experiments/common-coordinate-width/`).

Inside each: `checkpoints/best_model.pth`, `history.pt`,
`predictions/<patient>.npz`, `plots/<patient>/*.png`. Never write
outside your own experiment folder — this is what makes experiments
diffable/comparable without extra bookkeeping.

### How to reproduce notebook results

`FOLD=0` is the only fold either source notebook actually ran end to
end (though `training.split.lopo_splits` generates all 38 possible
LOPO folds — only one gets trained by default). To reproduce:

```bash
python -m preprocessing.build_dataset
python -m training.train --experiment-name baseline --fold 0
python -m evaluation.evaluate --experiment-name baseline --fold 0
```

Expect the *architecture, loss curve shape, and formulas* to match the
notebook; expect exact loss/MAE **numbers** to differ slightly, because
of the patient-exclusion discrepancy documented in §12 — this is
expected, not a bug to chase.

### How to compare experiments

Compare `experiments/<name>/history.pt` (train/val loss curves) and
`experiments/<name>/predictions/<patient>.npz` metrics (MAE/RMSE, peak
calibration, correlation analysis — all computed by
`evaluation.evaluate.evaluate_patient`) against `experiments/baseline/`
for the *same* `--fold`. Never compare across different folds — the
held-out patient's difficulty varies a lot (see the correlation-with-
variance finding in §13).

### How to document ablations

Add a short `## Ablation: <name>` section to this file (§13.4, "Future
ideas") once an experiment concludes, stating: what changed, the
hypothesis, the result (numbers, not vibes), and whether it's now the
new baseline or a dead end. Keep the losing experiments' branches around
(don't delete) — a documented negative result is still a result.

### Backward compatibility

Because only `width_expansion.py` should ever differ between
experiments, backward compatibility here means: the baseline
(`main`)'s `WidthExpansionBlock` constructor/forward signature is the
contract every experiment must honor (§9's step 2). If an experiment
*needs* a different signature (e.g. extra geometry inputs), that's a
signal to extend `MultimodalCNN.forward`'s inputs deliberately and
explicitly, not to silently change the contract — flag it and ask.

## 10. Preferred Claude workflow

1. Read `configs/config.py` and any directly relevant module before
   editing.
2. Cross-check intended behavior against `README.md`, this file, and
   `tests/` — the notebooks are thin wrappers now, not a source to diff
   against cell-by-cell (that diffing already happened; see git history
   for the design doc).
3. Decide: genuine regression, or does a test/expectation conflict with
   a documented constraint (§5)? Default to trusting documented
   constraints over a test's assumptions.
4. Minimal change; no unrelated cleanup bundled in.
5. Run `pytest`; fix or justify any failure.
6. Summarize per file: what changed and its scientific impact.
7. If a change would touch anything in §5, or you're unsure whether a
   test or production code is at fault, stop and ask before editing.

## 11. Reproduction status

**Not yet declared complete.** Every module is a direct port and the
full synthetic test suite passes, but end-to-end numerical comparison
against real patient data (the actual `DA exit data_new` dataset) has
not been run in this repo yet. Before calling reproduction "done":
1. Run `preprocessing.build_dataset` against the real data root.
2. Run `training.train`/`evaluation.evaluate` for `FOLD=0`.
3. Compare the resulting loss curve shape and metric ranges against the
   source notebook's printed output — expect numeric differences per
   §12, but the *shape* of the curve and *order of magnitude* of MAE/
   RMSE should match closely.

## 12. Known limitations / open questions

- **Patient exclusion discrepancy** (see README's "Notes on behavior
  preservation"): `02-sinogram-preparation.ipynb` was executed out of
  order — its patient-exclusion cell (`EXCLUDED = {P6, P25, P32}`) was
  re-run *after* every downstream cell (padding, normalization, npz
  saving), so the notebook's actually-saved dataset and everything
  `mmplusattention.ipynb` trained/evaluated on reflect an earlier state
  that excluded only P6/P25 (38 patients; P32 included — and P32 is the
  patient that set the saved `global_max` constant). This repo follows
  `{P6, P25, P32}` (37 patients) instead, per explicit user decision,
  prioritizing the current code + the TomoDirect patient list over the
  notebook's stale execution artifact. Consequence: sample counts, fold
  count, and the specific loss-curve numbers printed in the notebook
  will not reproduce bit-for-bit here, even though the pipeline logic is
  identical. If a future session needs bit-for-bit notebook
  reproduction, this is the first thing to revisit — flip
  `EXCLUDED_PATIENTS` to `{"P6", "P25"}` and re-run.
- **Only `FOLD=0` has ever actually been executed** (by either source
  notebook or this repo). The other 37 LOPO folds are mechanically
  supported (`training.split.lopo_splits` generates them all) but
  untested end-to-end — don't assume they behave identically without
  running them.
- Real-data end-to-end reproduction (§11) is outstanding.
- `preprocessing`'s padded/masked fields (4096-row storage padding) are
  saved but structurally dead weight from the training pipeline's
  perspective — kept for notebook fidelity, not because anything
  downstream needs them. A future cleanup could drop them from the
  `.npz` schema, but that's a schema change requiring explicit approval
  (§5/§8 of the parent instructions — treat `.npz` schema like a config
  constant).

## 13. Research hypotheses / roadmap (post-reproduction only)

**Hypothesis:** the learned `Linear(64 → 640)` in `WidthExpansionBlock`
is solving a fundamentally geometric problem (mapping 64 discrete MLC
leaves onto 640 continuous detector channels via the treatment
geometry) that a physics-based projection could solve more accurately
and with far fewer parameters, without hurting (and possibly helping)
reconstruction accuracy.

Planned experiments, in order, each touching only
`model/width_expansion.py`:

1. **Baseline (current)** — learned `Linear(64→640)`.
2. **Common-coordinate projection** — physics-based geometric mapping
   from leaf index to detector channel (SAD/SDD/leaf-pitch/detector-
   pitch style geometry, akin to `tomoqa`'s preprocessing geometry
   constants, but applied as a model-internal operation here rather
   than at preprocessing time).
3. **Hybrid** — common-coordinate projection + a small learnable
   refinement on top (bounded capacity, e.g. a 1D conv or narrow MLP
   applied post-projection).
4. **Physics-aware interpolation** — replace nearest/linear assumptions
   in the projection with an interpolation scheme informed by detector
   response physics.
5. **Continuous detector-coordinate embedding** — represent the
   64→640 mapping via a continuous coordinate embedding (e.g. Fourier
   features of detector position) fed through a small shared MLP,
   rather than either a dense linear layer or a fixed geometric table.

Each should be evaluated per §9's "How to compare experiments" before
moving to the next; do not stack multiple width-expansion ideas into
one branch.

**Explicitly out of scope** (per the parent task's instructions): no
architecture changes elsewhere, no Transformers, no GANs, no diffusion,
no residual-learning reframing. If a future idea seems to require any of
those, it belongs in a new research question, not this roadmap.
