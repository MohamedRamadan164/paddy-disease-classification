"""Verify the paper CNN against the layer shapes printed in Figure 4 (no TensorFlow needed)."""
import unittest

import config
from models import get_spec
from models.architecture_spec import count_parameters, output_shapes

# Figure 4 of Sharma et al. (2021): output shape of each layer (batch dimension omitted).
FIGURE_4 = [
    ("conv2d", (126, 126, 200)), ("batch_normalization", (126, 126, 200)), ("conv2d_1", (124, 124, 180)),
    ("max_pooling2d", (24, 24, 180)), ("batch_normalization_1", (24, 24, 180)), ("conv2d_2", (22, 22, 140)),
    ("batch_normalization_2", (22, 22, 140)), ("conv2d_3", (20, 20, 100)), ("conv2d_4", (18, 18, 50)),
    ("max_pooling2d_1", (3, 3, 50)), ("flatten", (450,)), ("dense", (180,)), ("dense_1", (100,)),
    ("dense_2", (50,)), ("dropout", (50,)),
]


class TestPaperArchitecture(unittest.TestCase):
    def test_shapes_match_figure_4(self):
        got = output_shapes(get_spec("paper_cnn"), config.INPUT_SHAPE, num_classes=10)
        self.assertEqual(got[:-1], FIGURE_4)
        self.assertEqual(got[-1], ("dense_3", (10,)))  # only the output layer is adapted

    def test_parameter_count(self):
        counts = count_parameters(get_spec("paper_cnn"), config.INPUT_SHAPE, 10)
        self.assertEqual(counts["total"], 834790)

    def test_baseline_is_smaller(self):
        paper = count_parameters(get_spec("paper_cnn"), config.INPUT_SHAPE, 10)["total"]
        base = count_parameters(get_spec("baseline_cnn"), config.INPUT_SHAPE, 10)["total"]
        self.assertLess(base * 5, paper)

    def test_unknown_model(self):
        with self.assertRaises(ValueError):
            get_spec("nope")


class TestKerasBuild(unittest.TestCase):
    def test_keras_shapes_match_spec(self):
        try:
            import tensorflow  # noqa: F401
        except ImportError:
            self.skipTest("TensorFlow not installed")
        from models import build_model

        for name in config.MODEL_NAMES:
            model = build_model(name, num_classes=10)
            expected = output_shapes(get_spec(name), config.INPUT_SHAPE, 10)
            for layer, (lname, shape) in zip(model.layers, expected):
                self.assertEqual(layer.name, lname)
                self.assertEqual(tuple(layer.output.shape[1:]), shape)
            self.assertEqual(model.count_params(), count_parameters(get_spec(name), config.INPUT_SHAPE, 10)["total"])


if __name__ == "__main__":
    unittest.main()
