"""Dataset statistics and charts -> results/dataset_analysis/.

Works from train.csv alone (before prepare_data) and adds split / image-size
statistics when data/ has been prepared.

    python -m scripts.analyze_dataset --dataset-dir D:\\paddy-disease-classification
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utils import data_split, visualization
from utils.dataset import load_split_arrays
from utils.logging_utils import setup_logging

logger = logging.getLogger("analyze_dataset")
OUT = config.RESULTS_DIR / "dataset_analysis"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=config.DATASET_ROOT)
    args = p.parse_args()
    setup_logging(config.LOGS_DIR / "analyze_dataset.log")
    OUT.mkdir(parents=True, exist_ok=True)

    csv_path = args.dataset_dir / config.TRAIN_CSV_NAME
    if not csv_path.is_file():
        logger.error("%s not found.", csv_path)
        raise SystemExit(1)
    df = pd.read_csv(csv_path)
    counts = df["label"].value_counts()
    stats = {
        "n_images": int(len(df)),
        "n_classes": int(counts.size),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 2),
    }
    for col in ("variety", "age"):
        if col in df.columns:
            stats[f"{col}_summary"] = (df[col].value_counts().to_dict() if col == "variety"
                                       else {k: float(v) for k, v in df[col].describe().items()})
    visualization.plot_class_distribution(counts, OUT / "class_distribution.png", "Paddy Disease - class distribution")
    if "variety" in df.columns:
        pd.crosstab(df["label"], df["variety"]).to_csv(OUT / "label_by_variety.csv")

    index_path = config.PROCESSED_DIR / "image_index.csv"
    if index_path.is_file():
        idx = pd.read_csv(index_path)
        ok = idx[idx["status"] == "ok"]
        stats["corrupted_images"] = int((idx["status"] != "ok").sum())
        stats["original_sizes_hxw"] = {f"{h}x{w}": int(c) for (h, w), c in
                                       ok.groupby(["orig_height", "orig_width"]).size().sort_values(ascending=False).head(10).items()}
        stats["n_unique_sizes"] = int(ok.groupby(["orig_height", "orig_width"]).ngroups)

    meta_path = config.SPLITS_DIR / "split_metadata.csv"
    if meta_path.is_file():
        meta = pd.read_csv(meta_path)
        stats["split_sizes"] = meta["split"].value_counts().to_dict()
        table = pd.crosstab(meta["label"], meta["split"])[list(data_split.SPLITS)]
        table.to_csv(OUT / "split_class_counts.csv")
        visualization.plot_split_distribution(table, OUT / "split_distribution.png")
        mapping = data_split.load_class_mapping(config.SPLITS_DIR)
        names = data_split.class_names_in_order(mapping)
        x, y = load_split_arrays("train", config.PROCESSED_DIR)
        visualization.plot_sample_grid(x, y, names, OUT / "sample_images.png")
    else:
        logger.info("Split metadata not found; run prepare_data for split charts and image-size statistics.")

    (OUT / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Statistics written to %s", OUT)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
