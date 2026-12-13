"""Model registry: build_model('paper_cnn' | 'baseline_cnn' | 'mobilenet_v2', ...)."""
from typing import Tuple

import config


def get_spec(name: str):
    """Return the framework-independent layer spec of a model (no TensorFlow needed)."""
    if name == "paper_cnn":
        from models.paper_cnn import PAPER_CNN_SPEC
        return PAPER_CNN_SPEC
    if name == "baseline_cnn":
        from models.baseline_cnn import BASELINE_CNN_SPEC
        return BASELINE_CNN_SPEC
    raise ValueError(f"Unknown spec-based model '{name}'. Choose from {config.MODEL_NAMES}.")


def build_model(name: str, num_classes: int, input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
                dropout_rate: float = None):
    """Build an uncompiled Keras model by name. dropout_rate=None uses the config default."""
    if name == "paper_cnn":
        from models.paper_cnn import build_paper_cnn
        rate = config.PAPER_DROPOUT_RATE if dropout_rate is None else dropout_rate
        return build_paper_cnn(num_classes, input_shape, rate)
    if name == "baseline_cnn":
        from models.baseline_cnn import build_baseline_cnn
        rate = config.BASELINE_DROPOUT_RATE if dropout_rate is None else dropout_rate
        return build_baseline_cnn(num_classes, input_shape, rate)
    if name == "mobilenet_v2":
        from models.mobilenet_cnn import build_mobilenet_v2
        rate = config.BASELINE_DROPOUT_RATE if dropout_rate is None else dropout_rate
        return build_mobilenet_v2(num_classes, input_shape, rate)
    raise ValueError(f"Unknown model '{name}'. Choose from {config.ALL_MODEL_NAMES}.")
