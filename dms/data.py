from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")
PIXEL_MEAN = 0.5
PIXEL_STD = 0.25


class DrowsinessDataset(Dataset):
    """Eye crops with binary labels (1 = drowsy, 0 = alert).

    Expects `<root>/<split>.npz` as written by `scripts/make_data.py`.
    Returns `(image, label)` where image is a float tensor [1, 32, 32]
    normalized with PIXEL_MEAN / PIXEL_STD and label is an int64 scalar.
    """

    def __init__(self, root, split="train"):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        path = Path(root) / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python scripts/make_data.py` first.")
        with np.load(path) as data:
            self.images = data["images"]
            self.labels = data["labels"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx].astype(np.float32) / 255.0
        image = (image - PIXEL_MEAN) / PIXEL_STD
        return torch.from_numpy(image)[None], torch.tensor(self.labels[idx], dtype=torch.int64)
