"""Synthetic eye-crop generator.

Each sample is a 32x32 grayscale crop of a single eye. Drowsy samples have a
mostly closed eyelid (low eye openness), alert samples an open one. The two
openness ranges overlap and a small fraction of labels is flipped, so the task
is learnable but not trivially separable.
"""

from pathlib import Path

import numpy as np

IMAGE_SIZE = 32
DROWSY_FRACTION = 0.25
LABEL_NOISE = 0.03
DROWSY_OPENNESS = (0.05, 0.50)
ALERT_OPENNESS = (0.35, 1.00)
EYE_HALF_WIDTH = 10.0
EYE_MAX_HALF_HEIGHT = 7.0
PUPIL_RADIUS = 4.0
MAX_SHIFT_PX = 3


def _render_eye(rng: np.random.Generator, openness: float) -> np.ndarray:
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
    cy = IMAGE_SIZE / 2 + rng.integers(-MAX_SHIFT_PX, MAX_SHIFT_PX + 1)
    cx = IMAGE_SIZE / 2 + rng.integers(-MAX_SHIFT_PX, MAX_SHIFT_PX + 1)

    skin = rng.uniform(120, 190)
    img = np.full((IMAGE_SIZE, IMAGE_SIZE), skin, dtype=np.float32)

    half_height = max(openness * EYE_MAX_HALF_HEIGHT, 0.5)
    eye = ((xx - cx) / EYE_HALF_WIDTH) ** 2 + ((yy - cy) / half_height) ** 2 <= 1.0
    img[eye] = rng.uniform(200, 240)

    pupil = ((xx - cx) ** 2 + (yy - cy) ** 2 <= PUPIL_RADIUS**2) & eye
    img[pupil] = rng.uniform(10, 50)

    lid = np.abs(((xx - cx) / EYE_HALF_WIDTH) ** 2 + ((yy - cy) / half_height) ** 2 - 1.0) < 0.15
    img[lid] = skin * 0.5

    img += rng.normal(0, 8, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate `n` samples. Returns (images uint8 [n, 32, 32], labels int64 [n])."""
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < DROWSY_FRACTION).astype(np.int64)
    images = np.empty((n, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    for i, drowsy in enumerate(labels):
        low, high = DROWSY_OPENNESS if drowsy else ALERT_OPENNESS
        images[i] = _render_eye(rng, rng.uniform(low, high))
    flip = rng.random(n) < LABEL_NOISE
    labels[flip] = 1 - labels[flip]
    return images, labels


def write_dataset(root, n_train=4000, n_val=1000, n_test=1000, seed=0) -> None:
    """Write train/val/test splits as `<root>/<split>.npz`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for offset, (split, n) in enumerate((("train", n_train), ("val", n_val), ("test", n_test))):
        images, labels = make_split(n, seed=seed + offset)
        np.savez_compressed(root / f"{split}.npz", images=images, labels=labels)
