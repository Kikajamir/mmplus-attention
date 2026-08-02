"""Training loop: one LOPO fold, checkpoint-on-improve, loss history."""

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from configs.config import (
    DEVICE,
    EPOCHS,
    EXPERIMENTS_DIR,
    FOLD,
    HISTORY_FILENAME,
    CHECKPOINT_FILENAME,
    LEARNING_RATE,
    NUM_WORKERS,
    PROCESSED_DATASET_DIR,
    SCHEDULER_FACTOR,
    SCHEDULER_MODE,
    SCHEDULER_PATIENCE,
    STRIDE,
    WINDOW_SIZE,
)
from data.dataset import MultimodalDataset
from data.patient_index import list_patient_files
from model.losses import WeightedHuberLoss
from model.multimodal_cnn import MultimodalCNN
from training.dataloaders import build_dataloaders
from training.seed import set_seed
from training.split import lopo_splits, select_fold

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device = DEVICE,
) -> float:
    model.train()
    running_loss = 0.0

    for batch in loader:
        planned = batch["planned"].to(device)
        metadata = batch["metadata"].to(device)
        target = batch["target"].to(device)

        optimizer.zero_grad()

        prediction = model(planned, metadata)
        loss = criterion(prediction, target)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)


def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device = DEVICE,
) -> float:
    model.eval()
    running_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            planned = batch["planned"].to(device)
            metadata = batch["metadata"].to(device)
            target = batch["target"].to(device)

            prediction = model(planned, metadata)
            loss = criterion(prediction, target)

            running_loss += loss.item()

    return running_loss / len(loader)


def run_training(
    model: torch.nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epochs: int,
    checkpoint_path: Path,
    history_path: Path,
    device: torch.device = DEVICE,
) -> dict[str, list[float]]:
    """Train for `epochs`, saving `model.state_dict()` whenever
    validation loss improves, and the full loss history at the end.

    Note: the source notebook's training-loop cell has a typo in this
    checkpoint-save line (`model. tate_dict()`, broken indentation) that
    cannot execute as written. The 100-epoch loss curve it printed could
    only have been produced by the syntactically valid form implemented
    here (`model.state_dict()`) -- the displayed source was edited after
    that run without being re-executed.
    """
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    train_history: list[float] = []
    val_history: list[float] = []

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, test_loader, criterion, device)

        scheduler.step(val_loss)

        train_history.append(train_loss)
        val_history.append(val_loss)

        logger.info(
            "Epoch %03d/%d | Train %.6f | Validation %.6f",
            epoch + 1,
            epochs,
            train_loss,
            val_loss,
        )

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)

    logger.info("Best Validation Loss : %s", best_loss)

    history = {"train_loss": train_history, "val_loss": val_history}
    torch.save(history, history_path)

    return history


def main() -> None:
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Train mmplus_attention on one LOPO fold.")
    parser.add_argument("--processed-dataset-dir", type=Path, default=PROCESSED_DATASET_DIR)
    parser.add_argument("--fold", type=int, default=FOLD)
    parser.add_argument("--experiment-name", type=str, default="baseline")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help=(
            "DataLoader worker count. Defaults to configs.config.NUM_WORKERS "
            "(matching the source notebook). On some Windows + CPU-only torch "
            "setups, num_workers>0 crashes with an access violation when "
            "workers are spawned against the real (non-synthetic) dataset -- "
            "pass --num-workers 0 there. See PIPELINE_AUDIT.md."
        ),
    )
    args = parser.parse_args()

    set_seed()

    patient_files = list_patient_files(args.processed_dataset_dir)
    splits = lopo_splits(patient_files)
    train_files, test_files = select_fold(patient_files, splits, args.fold)

    train_dataset = MultimodalDataset(train_files, WINDOW_SIZE, STRIDE)
    test_dataset = MultimodalDataset(test_files, WINDOW_SIZE, STRIDE)

    train_loader, test_loader = build_dataloaders(
        train_dataset, test_dataset, num_workers=args.num_workers
    )

    model = MultimodalCNN().to(DEVICE)
    criterion = WeightedHuberLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=SCHEDULER_MODE,
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
    )

    experiment_dir = EXPERIMENTS_DIR / args.experiment_name
    run_training(
        model,
        train_loader,
        test_loader,
        optimizer,
        criterion,
        scheduler,
        args.epochs,
        checkpoint_path=experiment_dir / "checkpoints" / CHECKPOINT_FILENAME,
        history_path=experiment_dir / HISTORY_FILENAME,
    )


if __name__ == "__main__":
    main()
