"""Build a Keras model from a list of LayerSpec."""
from typing import List, Tuple

from models.architecture_spec import LayerSpec, layer_names


def build_from_spec(spec: List[LayerSpec], input_shape: Tuple[int, int, int], num_classes: int,
                    dropout_rate: float, model_name: str):
    """Create a Sequential Keras model. Layer names follow Keras' automatic naming."""
    from tensorflow import keras
    from tensorflow.keras import layers

    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")

    keras_layers = [keras.Input(shape=input_shape)]
    for name, s in zip(layer_names(spec), spec):
        activation = "relu" if s.relu else None
        if s.kind == "conv":
            keras_layers.append(layers.Conv2D(s.filters, (s.kernel, s.kernel), padding=s.padding,
                                              activation=activation, name=name))
        elif s.kind == "bn":
            keras_layers.append(layers.BatchNormalization(name=name))
        elif s.kind == "maxpool":
            stride = s.stride or s.pool
            keras_layers.append(layers.MaxPooling2D(pool_size=(s.pool, s.pool), strides=(stride, stride), name=name))
        elif s.kind == "flatten":
            keras_layers.append(layers.Flatten(name=name))
        elif s.kind == "gap":
            keras_layers.append(layers.GlobalAveragePooling2D(name=name))
        elif s.kind == "dense":
            keras_layers.append(layers.Dense(s.units, activation=activation, name=name))
        elif s.kind == "dropout":
            keras_layers.append(layers.Dropout(dropout_rate, name=name))
        elif s.kind == "output":
            keras_layers.append(layers.Dense(num_classes, activation="softmax", name=name))
        else:
            raise ValueError(f"Unknown layer kind: {s.kind}")
    return keras.Sequential(keras_layers, name=model_name)
