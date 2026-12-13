"""Stratified train / validation / test split and its persisted metadata."""
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def make_class_mapping(labels: pd.Series) -> Dict[str, int]:
    """Alphabetical, deterministic class -> index mapping."""
    return {name: idx for idx, name in enumerate(sorted(labels.unique()))}


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    test_ratio: float = config.TEST_RATIO,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Add a `split` column (train/val/test), stratified by label.

    Rows are returned grouped by split (train, val, test) in a stable order. That order
    is the order of the arrays saved by scripts/prepare_data.py.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.")
    df = df.reset_index(drop=True)
    idx = np.arange(len(df))
    train_idx, rest_idx = train_test_split(
        idx, test_size=val_ratio + test_ratio, stratify=df["label"], random_state=seed
    )
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=df.loc[rest_idx, "label"],
        random_state=seed,
    )
    out = []
    for name, part in zip(SPLITS, (train_idx, val_idx, test_idx)):
        chunk = df.loc[np.sort(part)].copy()
        chunk["split"] = name
        out.append(chunk)
    return pd.concat(out, ignore_index=True)


def assert_no_leakage(df: pd.DataFrame) -> None:
    """Raise if any image id or file hash appears in more than one split."""
    if df["image_id"].duplicated().any():
        raise AssertionError("An image_id appears more than once in the split table.")
    if "md5" in df.columns:
        per_hash = df.groupby("md5")["split"].nunique()
        if (per_hash > 1).any():
            raise AssertionError("Identical image content appears in more than one split.")


def split_summary(df: pd.DataFrame, class_mapping: Dict[str, int], seed: int) -> Dict:
    """Counts per split and class, plus the settings used (for reproducibility)."""
    counts = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    return {
        "seed": seed,
        "image_size": config.IMAGE_SIZE,
        "ratios": {"train": config.TRAIN_RATIO, "val": config.VAL_RATIO, "test": config.TEST_RATIO},
        "total_images": int(len(df)),
        "split_sizes": {s: int((df["split"] == s).sum()) for s in SPLITS},
        "class_mapping": class_mapping,
        "per_split_class_counts": {s: {k: int(v) for k, v in counts.loc[s].items()} for s in counts.index},
    }


def save_split(df: pd.DataFrame, class_mapping: Dict[str, int], seed: int, splits_dir: Path = config.SPLITS_DIR) -> None:
    """Write split_metadata.csv, class_mapping.json and split_summary.json."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(splits_dir / "split_metadata.csv", index=False)
    (splits_dir / "class_mapping.json").write_text(json.dumps(class_mapping, indent=2), encoding="utf-8")
    (splits_dir / "split_summary.json").write_text(
        json.dumps(split_summary(df, class_mapping, seed), indent=2), encoding="utf-8"
    )
    logger.info("Split metadata saved to %s", splits_dir)


def load_class_mapping(splits_dir: Path = config.SPLITS_DIR) -> Dict[str, int]:
    path = Path(splits_dir) / "class_mapping.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `python -m scripts.prepare_data` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def class_names_in_order(class_mapping: Dict[str, int]) -> List[str]:
    return [name for name, _ in sorted(class_mapping.items(), key=lambda kv: kv[1])]
