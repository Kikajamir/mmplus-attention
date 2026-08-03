"""Sequentially train + evaluate a list of LOPO folds.

Pure orchestration around the existing CLI entry points
(`python -m training.train`, `python -m evaluation.evaluate`) -- it does
not import or touch any model/preprocessing/dataset/training/evaluation
code itself, and never modifies configs/config.py. Fold selection is
always via the existing --fold CLI argument.

For each fold N in the given list:
  1. Resolve the held-out test patient (read-only, via data/training.split)
     and print a banner before starting.
  2. Run `python -m training.train --experiment-name fold_N --fold N`.
  3. On success, immediately run
     `python -m evaluation.evaluate --experiment-name fold_N --fold N`.
  4. Parse the patient MAE/RMSE evaluation.evaluate logs, print a
     completion summary, append a row to experiments/lopo_summary.csv,
     and print the running mean MAE/RMSE across all rows in that CSV.
  5. On any failure (non-zero exit code from either subprocess), stop
     immediately and report exactly which fold and which stage failed --
     later folds in the list are not attempted.

Usage:
    python run_lopo_folds.py 2 3
    python run_lopo_folds.py 2 3 --num-workers 0
"""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs.config import PROCESSED_DATASET_DIR, EXPERIMENTS_DIR
from data.patient_index import list_patient_files
from training.split import lopo_splits, select_fold

REPO_ROOT = Path(__file__).resolve().parent
SUMMARY_CSV = EXPERIMENTS_DIR / "lopo_summary.csv"
CSV_FIELDS = ["Fold", "TestPatient", "MAE", "RMSE"]

MAE_RMSE_RE = re.compile(r"MAE=([0-9.eE+-]+)\s*\|\s*RMSE=([0-9.eE+-]+)")


def resolve_test_patient(fold: int) -> str:
    """Read-only lookup of a fold's held-out patient (same split logic
    training.train/evaluation.evaluate use internally; does not mutate
    anything)."""
    patient_files = list_patient_files(Path(PROCESSED_DATASET_DIR))
    splits = lopo_splits(patient_files)
    _, test_files = select_fold(patient_files, splits, fold)
    return test_files[0].stem


def run_stage(cmd: list[str], label: str) -> str:
    """Run a subprocess, streaming its output live while also capturing
    it (stdout+stderr combined, since logging.basicConfig sends INFO
    lines to stderr). Returns the captured combined output on success;
    raises RuntimeError on non-zero exit.
    """
    print(f"  $ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    for line in proc.stdout:
        print(f"    {line}", end="")
        lines.append(line)
    proc.wait()
    output = "".join(lines)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit code {proc.returncode}"
        )
    return output


def append_summary_row(fold: int, patient: str, mae: float, rmse: float) -> None:
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not SUMMARY_CSV.exists()
    with open(SUMMARY_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {"Fold": fold, "TestPatient": patient, "MAE": mae, "RMSE": rmse}
        )


def running_means() -> tuple[float, float, int]:
    if not SUMMARY_CSV.exists():
        return 0.0, 0.0, 0
    with open(SUMMARY_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0.0, 0.0, 0
    maes = [float(r["MAE"]) for r in rows]
    rmses = [float(r["RMSE"]) for r in rows]
    return sum(maes) / len(maes), sum(rmses) / len(rmses), len(rows)


def run_fold(fold: int, num_workers: int | None) -> None:
    test_patient = resolve_test_patient(fold)
    experiment_name = f"fold_{fold}"

    print("=" * 60)
    print(f"Training Fold {fold}")
    print(f"Test Patient: {test_patient}")
    print("=" * 60)

    train_cmd = [
        sys.executable, "-m", "training.train",
        "--experiment-name", experiment_name,
        "--fold", str(fold),
    ]
    if num_workers is not None:
        train_cmd += ["--num-workers", str(num_workers)]

    try:
        run_stage(train_cmd, f"Fold {fold} training")
    except RuntimeError as e:
        print(f"\n[FAILED] Fold {fold} FAILED during TRAINING: {e}")
        raise

    eval_cmd = [
        sys.executable, "-m", "evaluation.evaluate",
        "--experiment-name", experiment_name,
        "--fold", str(fold),
    ]
    try:
        eval_output = run_stage(eval_cmd, f"Fold {fold} evaluation")
    except RuntimeError as e:
        print(f"\n[FAILED] Fold {fold} FAILED during EVALUATION: {e}")
        raise

    match = MAE_RMSE_RE.search(eval_output)
    if not match:
        raise RuntimeError(
            f"Fold {fold} evaluation completed but MAE/RMSE could not be "
            f"parsed from its output -- refusing to write a summary row."
        )
    mae, rmse = float(match.group(1)), float(match.group(2))

    append_summary_row(fold, test_patient, mae, rmse)

    print(f"\nFold {fold} complete")
    print(f"MAE = {mae:.6f}")
    print(f"RMSE = {rmse:.6f}")

    mean_mae, mean_rmse, n = running_means()
    print(f"\nRunning mean over {n} completed fold(s): MAE = {mean_mae:.6f}  RMSE = {mean_rmse:.6f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequentially train + evaluate a list of LOPO folds."
    )
    parser.add_argument("folds", type=int, nargs="+", help="Fold numbers to run, in order (e.g. 2 3)")
    parser.add_argument(
        "--num-workers", type=int, default=None,
        help=(
            "Forwarded to training.train's --num-workers. Leave unset to "
            "use configs.config.NUM_WORKERS (the notebook default). On "
            "this Windows/CPU environment, NUM_WORKERS=2 was found to "
            "crash on real data (see PIPELINE_AUDIT.md section 7) -- "
            "pass --num-workers 0 here if you hit that."
        ),
    )
    args = parser.parse_args()

    for fold in args.folds:
        try:
            run_fold(fold, args.num_workers)
        except RuntimeError as e:
            print("\n" + "!" * 60)
            print(f"STOPPING: fold {fold} failed. Remaining folds not attempted: "
                  f"{args.folds[args.folds.index(fold) + 1:]}")
            print(f"Reason: {e}")
            print("!" * 60)
            sys.exit(1)

    print("All requested folds completed successfully.")


if __name__ == "__main__":
    main()
