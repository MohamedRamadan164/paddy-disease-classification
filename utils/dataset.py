"""Loading the cached arrays and building tf.data pipelines."""
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)


def load_split_arrays(split: str, processed_dir: Path = config.PROCESSED_DIR) -> Tuple[np.ndarray, np.ndarray]:
    """Load (images uint8 [N,H,W,3], labels int32 [N]) for 'train', 'val' or 'test'."""
    processed_dir = Path(processed_dir)
    x_path, y_path = processed_dir / f"{split}_images.npy", processed_dir / f"{split}_labels.npy"
    for p in (x_path, y_path):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found. Run `python -m scripts.prepare_data` first.")
    x, y = np.load(x_path), np.load(y_path)
    if len(x) != len(y):
        raise ValueError(f"Length mismatch for split '{split}': {len(x)} images vs {len(y)} labels.")
    return x, y


def subsample(x: np.ndarray, y: np.ndarray, max_samples: Optional[int], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Random subset (debug / smoke tests only)."""
    if max_samples is None or max_samples >= len(x):
        return x, y
    idx = np.random.default_rng(seed).choice(len(x), size=max_samples, replace=False)
    return x[idx], y[idx]


def compute_class_weights(y: np.ndarray) -> Dict[int, float]:
    """Balanced class weights (only used when --use-class-weights is passed)."""
    classes = np.unique(y)
    weights = len(y) / (len(classes) * np.bincount(y)[classes])
    return {int(c): float(w) for c, w in zip(classes, weights)}


def make_tf_dataset(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool = False,
    seed: int = config.SEED,
    augment: bool = False,
):
    """uint8 arrays -> batched float32 [0, 1] tf.data pipeline."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)

    def _prepare(image, label):
        image = tf.cast(image, tf.float32) / config.PIXEL_SCALE
        return image, label

    ds = ds.map(_prepare, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(lambda i, l: (tf.image.random_flip_left_right(i), l), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
