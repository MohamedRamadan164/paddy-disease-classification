"""Simple baseline CNN (not from the paper).

Three small Conv-Pool blocks, global average pooling and one hidden dense layer.
No batch normalisation, ~8x fewer parameters than the paper CNN (102k vs 835k). It is trained on
exactly the same split and preprocessing.
"""
from typing import List, Tuple

import config
from models.architecture_spec import LayerSpec
from models.builder import build_from_spec

BASELINE_CNN_SPEC: List[LayerSpec] = [
    LayerSpec("conv", filters=32, padding="same"),
    LayerSpec("maxpool", pool=2),
    LayerSpec("conv", filters=64, padding="same"),
    LayerSpec("maxpool", pool=2),
    LayerSpec("conv", filters=128, padding="same"),
    LayerSpec("maxpool", pool=2),
    LayerSpec("gap"),
    LayerSpec("dense", units=64),
    LayerSpec("dropout"),
    LayerSpec("output"),
]


def build_baseline_cnn(num_classes: int, input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
                       dropout_rate: float = config.BASELINE_DROPOUT_RATE):
    return build_from_spec(BASELINE_CNN_SPEC, input_shape, num_classes, dropout_rate, model_name="baseline_cnn")
