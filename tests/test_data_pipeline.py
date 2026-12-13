"""End-to-end test of labeling -> preprocessing -> split -> cached arrays on synthetic images."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd

import config
from utils import data_labeling, data_split, metrics, preprocessing

CLASSES = ["blast", "hispa", "normal"]
PER_CLASS = 40


def make_fake_dataset(root: Path) -> None:
    rng = np.random.default_rng(0)
    rows = []
    for c in CLASSES:
        (root / "train_images" / c).mkdir(parents=True)
        for i in range(PER_CLASS):
            name = f"{c}_{i}.jpg"
            h, w = (60, 80) if i % 2 else (90, 70)
            cv2.imwrite(str(root / "train_images" / c / name), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
            rows.append({"image_id": name, "label": c, "variety": "ADT45", "age": 60})
    # one corrupted file and one byte-identical duplicate
    (root / "train_images" / "blast" / "broken.jpg").write_bytes(b"not an image")
    rows.append({"image_id": "broken.jpg", "label": "blast", "variety": "X", "age": 50})
    src = root / "train_images" / "hispa" / "hispa_0.jpg"
    (root / "train_images" / "hispa" / "copy.jpg").write_bytes(src.read_bytes())
    rows.append({"image_id": "copy.jpg", "label": "hispa", "variety": "X", "age": 50})
    # listed in the csv but absent from disk
    rows.append({"image_id": "ghost.jpg", "label": "normal", "variety": "X", "age": 50})
    pd.DataFrame(rows).to_csv(root / "train.csv", index=False)


class TestPreprocessing(unittest.TestCase):
    def test_resize_and_normalize(self):
        img = np.random.default_rng(1).integers(0, 255, (50, 70, 3), dtype=np.uint8)
        out = preprocessing.resize_rgb(img)
        self.assertEqual(out.shape, config.INPUT_SHAPE)
        norm = preprocessing.normalize(out)
        self.assertEqual(norm.dtype, np.float32)
        self.assertTrue(0.0 <= norm.min() and norm.max() <= 1.0)

    def test_corrupted_bytes_raise(self):
        with self.assertRaises(preprocessing.ImageReadError):
            preprocessing.decode_image(b"garbage")
        with self.assertRaises(preprocessing.ImageReadError):
            preprocessing.decode_image(b"")

    def test_rgb_order_preserved(self):
        bgr = np.zeros((10, 10, 3), dtype=np.uint8)
        bgr[..., 2] = 255  # pure red in BGR
        ok, buf = cv2.imencode(".png", bgr)
        rgb = preprocessing.decode_image(buf.tobytes())
        self.assertEqual(tuple(rgb[0, 0]), (255, 0, 0))


class TestPipeline(unittest.TestCase):
    def test_prepare_data_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_fake_dataset(tmp / "raw")
            patches = {"PROCESSED_DIR": tmp / "processed", "SPLITS_DIR": tmp / "splits", "LOGS_DIR": tmp / "logs",
                       "IMAGE_SIZE": 128}
            from scripts import prepare_data

            argv = ["prepare_data", "--dataset-dir", str(tmp / "raw"), "--workers", "2"]
            with mock.patch.multiple(config, **patches), mock.patch.object(sys, "argv", argv):
                prepare_data.main()

                corrupted = pd.read_csv(tmp / "processed" / "corrupted_images.csv")
                self.assertEqual(corrupted["image_id"].tolist(), ["broken.jpg"])
                meta = pd.read_csv(tmp / "splits" / "split_metadata.csv")
                self.assertEqual(len(meta), 3 * PER_CLASS)  # broken, duplicate and ghost removed
                self.assertNotIn("copy.jpg", meta["image_id"].tolist())
                self.assertFalse(meta["image_id"].duplicated().any())
                self.assertEqual(set(meta["split"]), {"train", "val", "test"})
                # every class is present in every split (stratified)
                self.assertTrue((pd.crosstab(meta["label"], meta["split"]) > 0).all().all())

                total = 0
                for split in ("train", "val", "test"):
                    x = np.load(tmp / "processed" / f"{split}_images.npy")
                    y = np.load(tmp / "processed" / f"{split}_labels.npy")
                    part = meta[meta["split"] == split]
                    self.assertEqual(x.shape, (len(part), 128, 128, 3))
                    self.assertEqual(x.dtype, np.uint8)
                    # array order must follow metadata order
                    mapping = json.loads((tmp / "splits" / "class_mapping.json").read_text())
                    self.assertEqual(y.tolist(), [mapping[l] for l in part["label"]])
                    total += len(x)
                self.assertEqual(total, len(meta))
                self.assertEqual(mapping, {"blast": 0, "hispa": 1, "normal": 2})

    def test_split_is_deterministic_and_leak_free(self):
        df = pd.DataFrame({"image_id": [f"{i}.jpg" for i in range(300)], "label": ["a", "b", "c"] * 100})
        s1 = data_split.stratified_split(df, seed=1)
        s2 = data_split.stratified_split(df, seed=1)
        s3 = data_split.stratified_split(df, seed=2)
        pd.testing.assert_frame_equal(s1, s2)
        self.assertFalse(s1["image_id"].tolist() == s3["image_id"].tolist())
        data_split.assert_no_leakage(s1)
        self.assertEqual(s1["split"].value_counts().to_dict(), {"train": 210, "val": 45, "test": 45})
        bad = s1.copy()
        bad["md5"] = "same"
        with self.assertRaises(AssertionError):
            data_split.assert_no_leakage(bad)

    def test_row_with_wrong_label_is_reported_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fake_dataset(root)
            csv = pd.read_csv(root / "train.csv")
            csv.loc[0, "label"] = "hispa"  # blast_0.jpg is stored under blast/, so train_images/hispa/blast_0.jpg does not exist
            csv.to_csv(root / "train.csv", index=False)
            df = data_labeling.build_metadata(root)
            self.assertFalse(df.loc[0, "found"])

    def test_missing_dataset_dir(self):
        with self.assertRaises(FileNotFoundError):
            data_labeling.build_metadata(Path("/definitely/not/here"))


class TestMetrics(unittest.TestCase):
    def test_metrics_values(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 0])
        m = metrics.compute_metrics(y_true, y_pred, ["a", "b", "c"])
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertEqual(m["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
        self.assertAlmostEqual(m["per_class"]["b"]["precision"], 2 / 3)
        self.assertAlmostEqual(m["per_class"]["a"]["recall"], 0.5)
        self.assertIn("macro_avg", metrics.format_report(m))

    def test_class_never_predicted(self):
        m = metrics.compute_metrics(np.array([0, 1]), np.array([0, 0]), ["a", "b"])
        self.assertEqual(m["per_class"]["b"]["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
