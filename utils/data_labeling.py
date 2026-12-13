"""Build the labelled image index from the original Kaggle files.

Labels come from train.csv; the folder the file sits in (train_images/<label>/)
is used as a second, independent source of the label and the two are cross-checked.
"""
import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

import config

logger = logging.getLogger(__name__)


def _resolve_path(images_dir: Path, label: str, image_id: str) -> Optional[Path]:
    """Find an image on disk: train_images/<label>/<id> first, then a flat train_images/<id>."""
    for candidate in (images_dir / label / image_id, images_dir / image_id):
        if candidate.is_file():
            return candidate
    return None


def labels_from_folders(images_dir: Path) -> pd.DataFrame:
    """Fallback when train.csv is unavailable: use sub-folder names as labels."""
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    rows = [
        {"image_id": p.name, "label": p.parent.name}
        for p in sorted(images_dir.glob("*/*"))
        if p.suffix.lower() in config.IMAGE_EXTENSIONS
    ]
    if not rows:
        raise FileNotFoundError(f"No images found under {images_dir}/<label>/")
    return pd.DataFrame(rows)


def build_metadata(dataset_root: Path = config.DATASET_ROOT, use_folders_only: bool = False) -> pd.DataFrame:
    """Return a DataFrame with image_id, label, (variety, age), path, found.

    `path` is stored relative to the images directory so the metadata stays portable.
    """
    dataset_root = Path(dataset_root)
    images_dir = dataset_root / config.TRAIN_IMAGES_DIRNAME
    csv_path = dataset_root / config.TRAIN_CSV_NAME

    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Image folder not found: {images_dir}\n"
            f"Set PADDY_DATASET_DIR or pass --dataset-dir (expected <root>/{config.TRAIN_IMAGES_DIRNAME}/<label>/)."
        )

    if use_folders_only or not csv_path.is_file():
        if not use_folders_only:
            logger.warning("%s not found; using folder names as labels.", csv_path)
        df = labels_from_folders(images_dir)
    else:
        df = pd.read_csv(csv_path)
        missing_cols = {"image_id", "label"} - set(df.columns)
        if missing_cols:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing_cols)}")
        if df["image_id"].duplicated().any():
            raise ValueError(f"{csv_path} contains duplicated image_id values.")

    resolved = [_resolve_path(images_dir, r.label, r.image_id) for r in df.itertuples()]
    df["found"] = [p is not None for p in resolved]
    df["path"] = [p.relative_to(images_dir).as_posix() if p is not None else "" for p in resolved]

    # Cross-check CSV label vs. folder name
    in_folder = df["path"].str.contains("/", regex=False)
    folder_label = df["path"].str.split("/").str[0]
    mismatch = in_folder & (folder_label != df["label"])
    if mismatch.any():
        raise ValueError(f"{int(mismatch.sum())} images have a CSV label different from their folder name.")

    n_missing = int((~df["found"]).sum())
    if n_missing:
        logger.warning("%d of %d listed images were not found on disk.", n_missing, len(df))
    logger.info("Metadata built: %d rows, %d classes.", len(df), df["label"].nunique())
    return df


def split_found_and_missing(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Separate rows whose file exists from those that do not."""
    return df[df["found"]].reset_index(drop=True), df[~df["found"]].reset_index(drop=True)
