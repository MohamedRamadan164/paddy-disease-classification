"""Reproducibility helpers."""
import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) TensorFlow/Keras."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        from tensorflow import keras

        keras.utils.set_random_seed(seed)  # seeds python, numpy and tensorflow together
    except ImportError:
        logger.warning("TensorFlow not installed; only Python and NumPy were seeded.")
    logger.info("Global random seed set to %d", seed)
