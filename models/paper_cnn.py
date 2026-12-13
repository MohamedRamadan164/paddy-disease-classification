"""CNN of Sharma et al. (2021), Figure 4 - re-implemented layer by layer.

Verified against the paper (see docs/paper_analysis.md):
  * layer order, filter counts, kernel sizes and the 5x5 / stride-5 pooling: Figure 4
  * padding: NOT stated; "valid" is the only padding that reproduces the output shapes
    printed in Figure 4 (128 -> 126 -> 124 -> 24 -> 22 -> 20 -> 18 -> 3, Flatten = 450)
  * activations: ReLU (convolution and hidden dense layers) and Softmax (output), Table 2.
    The figure does not show where ReLU sits; it is applied inside each Conv2D / Dense.
  * dropout rate: NOT stated in the paper -> config.PAPER_DROPOUT_RATE (assumption)
Only the output layer differs from the paper: 10 units (Paddy classes) instead of 3/4.
"""
from typing import List, Tuple

import config
from models.architecture_spec import LayerSpec
from models.builder import build_from_spec

PAPER_CNN_SPEC: List[LayerSpec] = [
    LayerSpec("conv", filters=200),
    LayerSpec("bn"),
    LayerSpec("conv", filters=180),
    LayerSpec("maxpool", pool=5, stride=5),
    LayerSpec("bn"),
    LayerSpec("conv", filters=140),
    LayerSpec("bn"),
    LayerSpec("conv", filters=100),
    LayerSpec("conv", filters=50),
    LayerSpec("maxpool", pool=5, stride=5),
    LayerSpec("flatten"),
    LayerSpec("dense", units=180),
    LayerSpec("dense", units=100),
    LayerSpec("dense", units=50),
    LayerSpec("dropout"),
    LayerSpec("output"),
]


def build_paper_cnn(num_classes: int, input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
                    dropout_rate: float = config.PAPER_DROPOUT_RATE):
    return build_from_spec(PAPER_CNN_SPEC, input_shape, num_classes, dropout_rate, model_name="paper_cnn")
