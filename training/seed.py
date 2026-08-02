"""Deterministic seeding, matching the notebook's reproducibility setup."""

import random

import numpy as np
import torch

from configs.config import SEED


def set_seed(seed: int = SEED) -> None:
    """Seed `random`, `numpy`, and `torch` (CPU + CUDA), and force
    deterministic cuDNN behavior.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
