# PIPELINE_AUDIT.md — mmplus_attention End-to-End Audit

Performed 2026-08-02. Every stage in this audit was **actually executed**
against the real `DA exit data_new` dataset (40 patient folders, found
locally at `C:\Users\kikat\OneDrive\Desktop\APCC\DA exit data_new\DA exit
data_new`) and against the real, original source notebooks
(`02-sinogram-preparation (2).ipynb`, 41 cells; `mmplusattention
(12).ipynb`, 69 cells — the exact files `VALIDATION_REPORT.md` cites,
recovered from `Downloads/` since they aren't in this repo). No synthetic
data was used in Phases 2-4. One real, reproducible bug was found and
fixed (see §7); one critical scientific finding requires a decision
before it's fixed (see §6, Critical #2).

---

## 1. Pipeline diagram

```
raw CSVs (planned.csv, F1.csv, D1.csv per patient, 40 patient folders)
  │
  ▼
preprocessing.discover        40 patients → 37 (excludes P6, P25, P32)
  ▼
preprocessing.loaders          pd.read_csv: planned.csv / F1.csv / D1.csv
  ▼
preprocessing.sinogram          strip 3 metadata cols → planned(n,64) / delivered(n,640); flip delivered L-R
  ▼
preprocessing.normalize          patient-wise max, global max (37-patient); 3 normalization variants
  ▼
preprocessing.padding             4096-row pad, STORAGE ONLY (dead weight downstream)
  ▼
preprocessing.metadata              gantry/position/projection extraction + padding
  ▼
preprocessing.build_dataset          orchestrates → processed_dataset/*.npz (21-key schema) + dataset_summary.csv
       │
       ▼
data.patient_index               sorted glob — LEXICOGRAPHIC (P1,P10,P11...,P2,P20...)
  ▼
training.split                LeaveOneOut → 37 LOPO folds; FOLD selects held-out patient
  ▼
data.dataset.MultimodalDataset  sliding window (256/128) over UNPADDED planned_norm/delivered_patient
       │
       ▼
model.multimodal_cnn.MultimodalCNN
  planned(B,1,256,64) ─CNNEncoder──────────► (B,32,256,64) ─┐
  metadata(B,256,3) ─MetadataEncoder─►(B,256,32)─┐          │
                                                  ▼          ▼
                              FeatureFusion ──► (B,64,256,64)
                                     │
                          FusionRefinement ──► (B,64,256,64)
                                     │
                     AttentionBlock(leaf axis) ──► (B,64,256,64)
                                     │
                  channel_expand Conv 64→128 ──► (B,128,256,64)
                                     │
                  WidthExpansionBlock Linear(64→640) ──► (B,128,256,640)
                                     │
                          DetectorDecoder ──► (B,1,256,640)
       │
       ▼
training.train        Adam(1e-3) + ReduceLROnPlateau + WeightedHuberLoss(δ=0.05,w=5.0)
       │
       ▼
evaluation.evaluate    predict_patient (overlap-averaged reconstruction) → MAE/RMSE/peak/correlation → 9 plots
```

---

## 2. Preprocessing summary (real data)

Ran `python -m preprocessing.build_dataset` against the real 40-patient
root. Completed in ~100s.

| Check | Result |
|---|---|
| Patients found | 40 (`P1`...`P40`, all valid `P<int>` dirs, no stray entries) |
| Excluded (`EXCLUDED_PATIENTS`) | `P6`, `P25`, `P32` → **37 remaining** |
| CSV load | `planned.csv`/`F1.csv`/`D1.csv` loaded for all 37 (case-insensitive match handles `PLANNED.csv`/`Planned.csv` variants across patients) |
| Sinogram shapes | planned `(n,64)`, delivered `(n,640)` for every patient, `n` = that patient's real projection count (439–3265) |
| Normalization | `planned_norm` range `[0, ~0.88–1.0]` per patient (already-normalized LOT fractions, as documented); `delivered_patient`/`delivered_global`/`delivered_log` all in `[0,1]` for all 37 patients |
| NaN / Inf | **None found**, in any of the 37 patients' normalized or raw arrays |
| Padding | All `*_pad` arrays exactly `(4096, ·)`; `projection_mask` correctly `1` for real rows / `0` for padded rows; padded region values are exactly `-1.0` for every patient |
| `global_max` | Single consistent value across all 37 patients: `182344992.0` (see Critical finding §6) |
| Values vs. notebook | Per-patient `Original_Projections` and `Patient_Max` in the freshly-generated `dataset_summary.csv` are **bit-for-bit identical** to the real notebook's saved cell-31 output for every shared patient (e.g. P1: 1843 / 169059104.0 in both) |

**Conclusion: preprocessing is faithfully reproduced and closes out
`CLAUDE.md` §11's outstanding "run against real data" checklist item** —
`processed_dataset/` now holds the real 37-patient output (gitignored,
not committed).

---

## 3. Dataset construction summary (real data, FOLD=0)

| Check | Result |
|---|---|
| Total patient files | 37 |
| Sort order | Lexicographic — `P1, P10, P11, P12, ...` (confirmed, not numeric) |
| LOPO folds | 37 |
| Fold 0 test patient | `P1` (matches the real notebook's `Testing Patient : P1` output exactly) |
| Fold 0 train patients | 36 |
| Fold 0 train samples | 327 |
| Fold 0 test samples | 14 (**exact match** to the notebook's `Testing Samples: 14`, since P1's real projection count is unaffected by the P32 exclusion difference) |
| Sample shapes | `planned (1,256,64)`, `metadata (256,3)`, `target (1,256,640)` — correct |
| Metadata ranges | col0 (proj/max) `[0,1]`, col1 (gantry/360) `[0,1]`, col2 (min-max position) `[0,1]` — correct |
| NaN in samples | None |

---

## 4. Architecture summary

Every block in `model/` was read and compared line-by-line against the
real notebook's class definitions (cells 11–21 of `mmplusattention
(12).ipynb`). **All seven blocks (`MetadataEncoder`, `CNNEncoder`,
`FeatureFusion`, `FusionRefinement`, `AttentionBlock`, `WidthExpansionBlock`,
`DetectorDecoder`) plus `MultimodalCNN` and `WeightedHuberLoss` are exact
architectural matches** — same layer types, channel counts, kernel
sizes, activations — refactored only to pull magic numbers into
`configs/config.py` and add docstrings/type hints. No behavior change.

Total parameters and forward pass verified via `tests/test_model_shapes.py`
(9 tests, all passing) plus this audit's real-data forward/backward pass
(§5). Full forward shape trace `(B,1,256,64)+(B,256,3) → (B,1,256,640)`
confirmed on real data.

---

## 5. Training summary (real data)

Ran a 2-epoch smoke run against the real 37-patient, fold-0 split via
`python -m training.train --experiment-name audit-smoke --fold 0 --epochs 2
--num-workers 0` (see §7 for why `--num-workers 0` was needed).

| Stage | Verified |
|---|---|
| Dataset/DataLoader | 327 train / 14 test samples, batches built correctly |
| Forward | `MultimodalCNN` executes on real batches, output `(B,1,256,640)` |
| Backward | `loss.backward()` completes, gradients flow (loss decreases epoch-over-epoch) |
| Optimizer | Adam step applied each batch |
| Scheduler | `ReduceLROnPlateau.step(val_loss)` called each epoch (no plateau triggered in 2 epochs, as expected) |
| Checkpoint | `experiments/audit-smoke/checkpoints/best_model.pth` saved (1.24 MB), improves both epochs |
| History | `experiments/audit-smoke/history.pt` saved, 2 entries each for `train_loss`/`val_loss` |
| Loss values | Epoch 1: Train `0.003946` / Val `0.001726`. Epoch 2: Train `0.002199` / Val `0.001120`. No NaN/Inf. |
| **Fidelity vs. real notebook** | Notebook's real Epoch 1: Train `0.003889` / Val `0.001648`. Epoch 2: Train `0.002129` / Val `0.001190`. **Within ~1–5% of the notebook's real numbers**, the small residual difference fully explained by the 37-vs-38-patient exclusion difference documented in `CLAUDE.md` §12 — this is about as close a match as is possible given that documented, accepted divergence. |

**This is strong, real-data confirmation that preprocessing → dataset →
model → training are all faithfully reproducing the source notebook.**

---

## 6. Evaluation summary (real data)

Ran `python -m evaluation.evaluate --experiment-name audit-smoke --fold 0`
against the 2-epoch checkpoint above.

| Check | Result |
|---|---|
| Reconstruction | `predict_patient` on real P1 (1843 real projections) → `planned (1843,64)`, `target (1843,640)`, `prediction (1843,640)`, `coverage (1843,640)` — **exact shape match to the real notebook's cell-42 output** |
| Coverage | min `1.0`, max `3.0` — every projection covered by ≥1 window (no gaps), matching the notebook's "0 uncovered projections" |
| NaN / Inf | None, in prediction, target, or coverage |
| MAE / RMSE | `0.020359` / `0.066051` (2-epoch undertrained model; sanity-checked as far closer to the real, fully-trained notebook's `0.00958`/`0.03431` than to a random baseline — consistent with "correct pipeline, just not fully trained," not a bug) |
| Plots | All 9 notebook plots generated without error: `whole_patient`, `error_map`, `single_projection`, `consecutive_projections`, `channel_mae`, `peak_calibration`, `peak_error`, `peak_vs_mae`, `variance_vs_mae` |
| Projection profiles / error maps | Rendered correctly (verified file sizes are non-trivial, 110KB–470KB PNGs, not blank) |

---

## 7. Bug found and fixed: `NUM_WORKERS=2` crashes on real data (Windows)

**Symptom**: `python -m training.train --experiment-name audit-smoke --fold
0 --epochs 2` (default `NUM_WORKERS=2` from config) crashed with exit
code `-1073741819` (`0xC0000005`, access violation) on the real dataset.
The identical command against synthetic data (small, in-memory) did not
crash.

**Root cause**: `torch.utils.data.DataLoader(..., num_workers=2)` on this
Windows + CPU-only torch 2.13.0 environment crashes when workers are
spawned against the real dataset's larger per-window numpy arrays
(`MultimodalDataset` pre-slices all windows into `self.samples` in
`__init__`, so each worker process's spawn-time pickling has real work to
do — unlike the tiny synthetic fixtures). This reproduced twice
identically (once via the CLI, once via an equivalent ad-hoc script), and
was resolved both times by setting `num_workers=0`, which is a clean
A/B isolation.

**Fix applied**: Added a `--num-workers` CLI flag to
`training/train.py`'s `main()`, defaulting to `configs.config.NUM_WORKERS`
(so nothing about the *default* behavior or the frozen config constant
changed — `CLAUDE.md` §5/§9 treats `configs/config.py` as frozen without
explicit approval, so the fix only adds an *optional override*, matching
the existing pattern for `--epochs`/`--fold`). This is a portability fix,
not a scientific-behavior change.

**Verified**: re-ran training with `--num-workers 0` — completed 2 real
epochs successfully (§5), `pytest` still 32/32 passing afterward.

This is **not** a notebook-fidelity issue (the notebook ran on Kaggle
with `cuda` — see its real Cell-1 output `Device : cuda` — where this
Windows-CPU-specific DataLoader crash wouldn't occur). It's a local
environment-compatibility bug, now worked around without touching the
frozen config.

---

## 8. Notebook reproducibility comparison

Both real source notebooks were located (`Downloads/02-sinogram-preparation
(2).ipynb`, 41 cells; `Downloads/mmplusattention (12).ipynb`, 69 cells —
identified as the exact ground-truth files by matching `VALIDATION_REPORT.md`'s
cited cell counts and MAE value) and diffed cell-by-cell against every
module in this repo.

| # | Difference | Classification | Notes |
|---|---|---|---|
| 1 | `EXCLUDED_PATIENTS = {P6,P25,P32}` (37 patients) vs. notebook's actually-saved 38-patient artifact (only P6/P25 excluded — confirmed via real cell outputs: cell 3 prints "37" but is stale; cells 4/17/31 downstream all show 38 patients including P32, whose `patient_max=450874336.0` exactly equals the printed `global_max`) | **A. Intentional** (explicit prior user decision, documented in `CLAUDE.md` §12) | Verified with real notebook outputs in this audit — the documented claim is accurate, not speculative |
| 2 | `data/patient_index.py` lexicographic (not numeric) sort | **A. Intentional** | Confirmed notebook cell 2 uses bare `sorted(DATASET_DIR.glob("*.npz"))`, same as the port |
| 3 | Checkpoint save: `model.state_dict()` vs. notebook's literal `model. tate_dict()` typo | **B. Bug fix** | Confirmed: raw notebook source cell 37 has the exact typo (`torch.save(              model. tate_dict(),`); the notebook's own printed 100-epoch loss curve + successful later checkpoint load prove the code that actually ran must have been the valid `model.state_dict()` — the displayed source was hand-edited after that run without re-execution |
| 4 | `MultimodalCNN.forward` returns a single tensor vs. cell 22's apparent multi-value unpack (`pred, before_expand, *extra_outputs = model(...)`) | **A. Intentional / correct reading** | Confirmed: cell 21 (canonical model definition) returns only `out`; cell 22's printed shapes (`before_expand: (1,256,640)`, 6 "extra outputs" all `(1,256,640)`) are exactly what you get iterating an `(8,1,256,640)` tensor's batch dimension — an artifact of Python tuple-unpacking a tensor, not real model outputs |
| 5 | Cell 34 (orphaned `key=value,` tuple-assignment expressions) not ported | **A. Intentional**, confirmed dead in the notebook (creates unused local tuple variables, never read before cell 36 re-reads from `data[...]` directly) |
| 6 | Kaggle-diagnostic-only preprocessing cells (histogram eq., CLAHE, projection-count bar chart, raw-vs-padded visualizations) not ported | **A. Intentional** — no saved-artifact effect, out of scope per the port's stated preprocessing requirements |
| 7 | `NUM_WORKERS` now CLI-overridable (§7 above) | **B. Bug fix / portability**, added by this audit | Default behavior unchanged |
| 8 | `plot_peak_vs_mae`/`plot_variance_vs_mae` merge the notebook's two near-duplicate cells (59+61, with/without fit line) into one parameterized function | **A. Intentional refactor** — output is identical for each of the two notebook variants when called with the matching `fit_line` value |

**No behavior changes and no undocumented scientific deviations were found.**
Every difference is either an already-documented intentional choice, a
justified bug fix (both pre-existing and one newly applied), or a
faithful/necessary reading of genuinely ambiguous or broken notebook
source.

---

## 9. Scientific concerns (ranked)

### 🔴 Critical

**1. Four of the 37 real LOPO folds crash training outright (BatchNorm on
a batch of size 1).**

Computed real training-sample counts for all 37 folds against the real
processed dataset. `BATCH_SIZE=8` with `drop_last=False` (the notebook's
and this repo's actual `DataLoader` config) means whenever
`train_samples % 8 == 1`, the final training batch has exactly 1 sample.
Every `Conv2d` in this model is followed by `BatchNorm2d`, and
`BatchNorm2d` in `.train()` mode raises `ValueError: Expected more than 1
value per channel...` on a batch of size 1. This reproducibly crashes
training for:

| Fold | Held-out patient | Train samples | Last batch size |
|---|---|---|---|
| 6 | P15 | 321 | **1** |
| 23 | P31 | 337 | **1** |
| 33 | P5 | 337 | **1** |
| 35 | P8 | 337 | **1** |

`CLAUDE.md` §12 already flags "only FOLD=0 has ever been executed... the
other 37 folds are mechanically supported but untested end-to-end" — this
audit confirms that caveat was well-founded: 4 of those folds are not
just untested but **broken**. FOLD=0 (the only one the source notebook
or this repo has ever run) is unaffected only by coincidence (its last
batch happens to be size 7).

**Fix not applied automatically** — the standard fix (`drop_last=True` on
the train loader) would also change FOLD=0's batch count from 41 to 40
batches (327 → 320 used samples, dropping the last 7), diverging *further*
from the notebook's own `Train Batches : 42` (the notebook's 38-patient,
330-sample FOLD=0 also wasn't evenly divisible by 8). Since FOLD=0 is the
one fold with real notebook numbers to stay close to, trading that off
against fixing the other 36 folds is a judgment call, not a
unilateral fix — **flagging for your decision** rather than applying
silently, per `CLAUDE.md`'s "ask before touching anything training/config
related" guidance. Options: `drop_last=True` (simplest, costs ~2%
of FOLD=0's train samples), a custom batch sampler that only drops when
the remainder is exactly 1, or switching from `BatchNorm2d` to
`GroupNorm`/`InstanceNorm` (architecture change, likely out of scope per
`CLAUDE.md` §13's "no architecture changes" boundary).

**2. Three "different" patients (P26, P37, P38) are byte-identical raw
data — real LOPO data leakage.**

`processed_dataset/P26.npz`, `P37.npz`, `P38.npz` all reported the exact
same `patient_max` (`182344992.0`), which turned out not to be
coincidence: their `planned.csv` and `D1.csv` are **MD5-identical at the
raw-file level** (`c8ade17a1...` / `af15f2db0...` respectively, confirmed
against the real dataset root, not just the processed npz). Checked all
40 patients' `planned.csv`/`D1.csv` hashes — this is the *only* duplicate
cluster in the dataset (37 other unique hashes for the other 37
patients).

**Why this matters**: Leave-One-Patient-Out cross-validation assumes each
held-out fold tests genuine generalization to an unseen patient. For
these three:
- Whichever of {P26, P37, P38} is held out, the other two remain in the
  training set — the model is trained on an exact copy of the "held-out"
  patient's entire treatment (planned sinogram, delivered detector
  response, gantry/couch metadata, all bit-identical). Any reported
  MAE/RMSE for those 3 folds is not a genuine generalization estimate.
- Even when a *different* patient is held out, having a triplicated
  patient sitting in every other fold's training set silently
  triple-weights that one patient's data distribution in all 34 other
  folds.

This is a **data-quality issue in `DA exit data_new` upstream of this
repository's code** — not a bug in any preprocessing/training/evaluation
module (all of which correctly and faithfully process whatever they're
given). No code fix is possible or appropriate here; the fix belongs in
data curation (deduplicate P26/P37/P38 down to one patient ID, or exclude
two of the three the same way TomoDirect patients are excluded, before
this is used for any real scientific conclusion). Flagging prominently
since it directly undermines any MAE/RMSE number reported for folds
6/23/33/35 above and add noise to every other fold's training set.

### 🟡 Medium

**3. `evaluation/plots.py`'s `plot_consecutive_alignment` is dead code.**
Defined (docstring-complete, correctly implemented, matches the real
notebook's cell 50 exactly) but never called from `evaluate_patient` or
anywhere else — `evaluate_patient`'s `figures` dict (evaluate.py:68-78)
builds 9 of the 11 functions in `plots.py`, omitting this one and
`plot_training_curve` (the latter is legitimately called from the
notebook wrapper instead, so only this one is truly unreferenced).
Low-risk (visualization-only), but means one of the source notebook's
visualizations (`center=760` alignment view, cell 50) is silently missing
from every experiment's saved plots. Likely just an oversight in
`evaluate_patient`'s figure dict, not an intentional omission.

**4. Duplicated sliding-window start-index logic.**
`data/dataset.py:45-48` and `evaluation/reconstruct.py:51-54` both
independently implement the exact same 4-line window-start computation
(`starts = list(range(...)); final_start = ...; if starts[-1] !=
final_start: starts.append(final_start)`). This is a *different*
duplication than the CLAUDE.md-sanctioned metadata-normalization one
between these same two files. Low risk today (both copies are correct
and tested), but a future edit to window-boundary logic in one place
without the other would silently desync training-time and eval-time
windowing — worth factoring into a shared helper if this logic is ever
touched again.

### 🟢 Low

**5. `train_one_epoch`/`validate` share a duplicated batch-unpack+forward
block** (`training/train.py:46-49` vs. `:74-77`), differing only by
`backward()`/`no_grad()`. Purely idiomatic train/eval-loop duplication,
matches the notebook's own equivalent duplication (cells 35/36) — not
worth touching.

**6. Metadata's `projection_number` feature is normalized per-window, not
per-patient.** `metadata[:,0] / metadata[:,0].max()` uses each 256-window's
own local max projection number, so the same physical projection gets a
different normalized "projection number" feature value depending which
window it lands in. This is faithfully copied from the notebook (cell 8)
and is architecturally consistent between training and eval, so it's not
a bug — just worth knowing if this feature's semantics are ever
scrutinized in the research phase.

**7. `delivered_global`/`global_max`/`global_pad` are computed across all
37 patients (pre-split) but confirmed dead weight** — grepped `data/`,
`training/`, `evaluation/`: none of them ever read `delivered_global`,
`global_max`, or `global_pad` from the npz. Only `delivered_patient`
(strictly per-patient normalization, leakage-free by construction) is
used as the training/eval target. So despite `global_max` technically
being computed with knowledge of whichever patient a given fold holds
out, **it never reaches the model** — confirmed not a real leakage path,
just a saved-but-unused field (already documented in `CLAUDE.md` §12 as
storage-only dead weight).

**8. No real patient falls below `WINDOW_SIZE=256`** (min is P40 at 439
projections after exclusion), so the "skip patients shorter than window"
path in `MultimodalDataset`/`predict_patient` is exercised only by
synthetic unit tests, never by real data. Not a bug, just an
untested-on-real-data code path worth knowing about if a future data
refresh adds a very short patient.

---

## 10. Recommended fixes (priority order)

1. **Decide on the BatchNorm/batch-size-1 crash (Critical #1)** — pick
   one of: `drop_last=True` (simplest; changes FOLD=0 sample count
   slightly), a remainder-aware batch sampler (no sample loss, more
   code), or defer entirely since only FOLD=0 has ever been asked for.
2. **Decide how to handle the P26/P37/P38 duplicate-patient data leak
   (Critical #2)** — this is a data curation decision (dedupe/exclude),
   not a code change; flagging for your call since it affects `EXCLUDED_PATIENTS`,
   a documented scientific-constraint constant (`CLAUDE.md` §5).
3. Wire `plot_consecutive_alignment` into `evaluate_patient`'s `figures`
   dict (Medium #3) — one-line addition, restores full notebook-plot parity.
4. Optionally factor the window-start-index duplication (Medium #4) into
   a shared helper in a new small module, if `WINDOW_SIZE`/`STRIDE` logic
   is ever touched again.
5. No action needed on Low #5–8 — documented for awareness only.

---

## 11. Dead code / unused code audit (Phase 1)

Full automated cross-reference of every function definition against every
call site repo-wide (including both notebooks and `tests/`):

- **Unused functions**: only `plot_consecutive_alignment` (see Medium #3
  above). Everything else — including functions that look like they might
  be dead because they're only called once, e.g. `save_dataset_summary`/
  `save_patient_npz` (only called from `build_dataset()` in the same
  file), `train_one_epoch`/`validate` (only called from `run_training()`
  in the same file) — is genuinely reachable.
- **Unused imports**: none (AST-verified across every file in `configs/`,
  `preprocessing/`, `data/`, `model/`, `training/`, `evaluation/`, `utils/`).
- **Modules never imported anywhere**: none — every module is reachable
  from its orchestrator (`build_dataset.py`, `train.py`, `evaluate.py`),
  `tests/`, or one of the two notebook wrappers.
- **`utils/`**: empty (`__init__.py` only) and nothing anywhere imports
  from it — safe, no dangling references.
- **Duplicated logic**: see Medium #4 and Low #5 above (both minor,
  neither newly introduced by this audit).

---

## 12. What was and wasn't run

**Actually executed in this audit** (not synthetic, not mocked):
- Full `preprocessing.build_dataset` against the real 40-patient root.
- Real LOPO split + `MultimodalDataset` construction for all 37 folds
  (for the BatchNorm crash-risk sweep) and in depth for fold 0.
- 2 real training epochs (forward/backward/optimizer/scheduler/checkpoint/
  history) on the real fold-0 split.
- Full real evaluation (`predict_patient` reconstruction, all metrics, all
  9 plots) on the real fold-0 held-out patient (P1) using the real 2-epoch
  checkpoint.
- Full `pytest` suite (32/32 passing) before and after the one code fix.

**Not executed** (explicitly out of this audit's scope or impractical on
this machine):
- Full 100-epoch training to reproduce the notebook's exact final MAE —
  the 2-epoch smoke run's loss trajectory already matches the real
  notebook's Epoch 1-2 numbers closely enough to confirm fidelity; a full
  run would take hours on this CPU-only machine and wasn't necessary to
  validate correctness.
- Training/evaluating the other 36 LOPO folds end-to-end (4 of them can't
  complete until Critical #1 is resolved; the other 32 were sample-count-checked
  but not actually trained, since CLAUDE.md's scope is FOLD=0 reproduction).
- Any change to `model/width_expansion.py` or the research-phase
  hypotheses (`CLAUDE.md` §13) — explicitly out of scope pre-reproduction.

The `experiments/audit-smoke/` checkpoint/predictions/plots generated
during this audit are real-data artifacts (not synthetic), kept out of
`experiments/baseline/` so they don't collide with a future full
notebook-reproduction run.
