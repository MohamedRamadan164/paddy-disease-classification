"""Framework-independent description of a CNN, plus pure-Python shape/parameter maths.

Keeping the architecture as data means (a) the Keras model is built from one single
source of truth and (b) the layer shapes can be checked against Figure 4 of the paper
without TensorFlow (see tests/test_architecture_spec.py).
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

Shape = Tuple[int, ...]


@dataclass(frozen=True)
class LayerSpec:
    kind: str                          # conv | bn | maxpool | flatten | gap | dense | dropout | output
    filters: Optional[int] = None      # conv: number of filters
    kernel: int = 3                    # conv: square kernel size
    padding: str = "valid"             # conv: "valid" or "same"
    pool: int = 2                      # maxpool: window size
    stride: Optional[int] = None       # maxpool: stride (defaults to pool)
    units: Optional[int] = None        # dense: number of units
    relu: bool = True                  # conv / dense: ReLU activation


# Keras-style automatic layer names, used in Figure 4 (conv2d, conv2d_1, ..., dense_3)
_PREFIX = {"conv": "conv2d", "bn": "batch_normalization", "maxpool": "max_pooling2d",
           "flatten": "flatten", "gap": "global_average_pooling2d", "dense": "dense",
           "output": "dense", "dropout": "dropout"}


def layer_names(spec: List[LayerSpec]) -> List[str]:
    counters: dict = {}
    names = []
    for layer in spec:
        prefix = _PREFIX[layer.kind]
        n = counters.get(prefix, 0)
        names.append(prefix if n == 0 else f"{prefix}_{n}")
        counters[prefix] = n + 1
    return names


def _spatial(size: int, kernel: int, stride: int, padding: str) -> int:
    if padding == "same":
        return -(-size // stride)          # ceil(size / stride)
    return (size - kernel) // stride + 1   # "valid"


def output_shapes(spec: List[LayerSpec], input_shape: Shape, num_classes: int) -> List[Tuple[str, Shape]]:
    """(layer name, output shape without the batch dimension) for each layer."""
    shape: Shape = tuple(input_shape)
    result = []
    for name, layer in zip(layer_names(spec), spec):
        if layer.kind == "conv":
            h, w, _ = shape
            shape = (_spatial(h, layer.kernel, 1, layer.padding), _spatial(w, layer.kernel, 1, layer.padding), layer.filters)
        elif layer.kind == "maxpool":
            stride = layer.stride or layer.pool
            h, w, c = shape
            shape = (_spatial(h, layer.pool, stride, "valid"), _spatial(w, layer.pool, stride, "valid"), c)
        elif layer.kind == "flatten":
            n = 1
            for d in shape:
                n *= d
            shape = (n,)
        elif layer.kind == "gap":
            shape = (shape[-1],)
        elif layer.kind == "dense":
            shape = (layer.units,)
        elif layer.kind == "output":
            shape = (num_classes,)
        # bn and dropout keep the shape
        result.append((name, shape))
    return result


def count_parameters(spec: List[LayerSpec], input_shape: Shape, num_classes: int) -> dict:
    """Trainable / non-trainable parameter counts computed by hand-formula."""
    trainable = non_trainable = 0
    shape: Shape = tuple(input_shape)
    for layer, (_, out_shape) in zip(spec, output_shapes(spec, input_shape, num_classes)):
        if layer.kind == "conv":
            trainable += layer.kernel * layer.kernel * shape[-1] * layer.filters + layer.filters
        elif layer.kind == "bn":
            trainable += 2 * shape[-1]          # gamma, beta
            non_trainable += 2 * shape[-1]      # moving mean, moving variance
        elif layer.kind in ("dense", "output"):
            trainable += shape[0] * out_shape[0] + out_shape[0]
        shape = out_shape
    return {"trainable": trainable, "non_trainable": non_trainable, "total": trainable + non_trainable}
