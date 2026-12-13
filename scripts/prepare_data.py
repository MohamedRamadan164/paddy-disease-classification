"""Stage 1: read the original images, validate, resize, split and cache.

    python -m scripts.prepare_data --dataset-dir D:\\paddy-disease-classification

Outputs
  data/splits/        split_metadata.csv, class_mapping.json, split_summary.json
  data/processed/     {train,val,test}_{images,labels}.npy, image_index.csv,
                      corrupted_images.csv, duplicate_images.csv
"""
import argparse
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utils import data_labeling, data_split, preprocessing
from utils.logging_utils import setup_logging
from utils.seed import set_global_seed

logger = logging.getLogger("prepare_data")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=config.DATASET_ROOT)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    p.add_argument("--folders-only", action="store_true", help="ignore train.csv, use folder names as labels")
    p.add_argument("--keep-duplicates", action="store_true", help="do not drop byte-identical images")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    return p.parse_args()


def process_all(df: pd.DataFrame, images_dir: Path, size: int, workers: int):
    """Load + resize every image. Returns (arrays or None, records) in row order."""
    def work(path_str: str):
        try:
            arr, h, w, md5 = preprocessing.load_and_resize(images_dir / path_str, size)
            return arr, {"orig_height": h, "orig_width": w, "md5": md5, "status": "ok", "error": ""}
        except preprocessing.ImageReadError as exc:
            return None, {"orig_height": 0, "orig_width": 0, "md5": "", "status": "corrupted", "error": str(exc)}

    arrays, records = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (arr, rec) in enumerate(pool.map(work, df["path"]), start=1):
            arrays.append(arr)
            records.append(rec)
            if i % 1000 == 0 or i == len(df):
                logger.info("Processed %d / %d images", i, len(df))
    return arrays, records


def main() -> None:
    args = parse_args()
    setup_logging(config.LOGS_DIR / "prepare_data.log")
    set_global_seed(args.seed)
    images_dir = args.dataset_dir / config.TRAIN_IMAGES_DIRNAME
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    try:
        df = data_labeling.build_metadata(args.dataset_dir, use_folders_only=args.folders_only)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    df, missing = data_labeling.split_found_and_missing(df)
    if df.empty:
        logger.error("No image files found. Check --dataset-dir.")
        raise SystemExit(1)

    arrays, records = process_all(df, images_dir, args.image_size, args.workers)
    index = pd.concat([df, pd.DataFrame(records)], axis=1)
    index.to_csv(config.PROCESSED_DIR / "image_index.csv", index=False)

    bad = index["status"] == "corrupted"
    index[bad].to_csv(config.PROCESSED_DIR / "corrupted_images.csv", index=False)
    logger.info("Corrupted/unreadable images removed: %d (listed in corrupted_images.csv)", int(bad.sum()))
    if len(missing):
        logger.info("Images listed in train.csv but missing on disk: %d", len(missing))

    index["_pos"] = np.arange(len(index))
    good = index[~bad].copy()

    dup = good["md5"].duplicated(keep="first")
    good[dup].drop(columns="_pos").to_csv(config.PROCESSED_DIR / "duplicate_images.csv", index=False)
    logger.info("Byte-identical duplicate images found: %d", int(dup.sum()))
    if dup.any() and config.DROP_EXACT_DUPLICATES and not args.keep_duplicates:
        good = good[~dup]
        logger.info("Duplicates dropped (keeping first occurrence).")

    mapping = data_split.make_class_mapping(good["label"])
    good["label_idx"] = good["label"].map(mapping).astype(int)
    split_df = data_split.stratified_split(good, seed=args.seed)
    data_split.assert_no_leakage(split_df)

    for split in data_split.SPLITS:
        part = split_df[split_df["split"] == split]
        x = np.stack([arrays[p] for p in part["_pos"]]).astype(np.uint8)
        y = part["label_idx"].to_numpy(dtype=np.int32)
        np.save(config.PROCESSED_DIR / f"{split}_images.npy", x)
        np.save(config.PROCESSED_DIR / f"{split}_labels.npy", y)
        logger.info("Split %-5s: %5d images, array shape %s", split, len(part), x.shape)

    data_split.save_split(split_df.drop(columns="_pos"), mapping, args.seed, splits_dir=config.SPLITS_DIR)
    logger.info("Done. Next: python -m scripts.analyze_dataset, then python -m scripts.train --model paper_cnn")


if __name__ == "__main__":
    main()
