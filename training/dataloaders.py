"""DataLoader construction for train/test `MultimodalDataset`s."""

from torch.utils.data import DataLoader

from configs.config import BATCH_SIZE, NUM_WORKERS
from data.dataset import MultimodalDataset


def build_dataloaders(
    train_dataset: MultimodalDataset,
    test_dataset: MultimodalDataset,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader]:
    """Train (shuffled) and test (ordered) loaders."""
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader
