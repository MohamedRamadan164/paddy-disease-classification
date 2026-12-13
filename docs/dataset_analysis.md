# Dataset analysis - Paddy Disease Classification

Source: <https://www.kaggle.com/competitions/paddy-disease-classification>. Different from every dataset in the paper (Sethy rice images, potato leaves) and not a subset of them.

## Verified facts
Verified from the supplied `train.csv` (script output: `results/dataset_analysis/dataset_stats.json`) and your folder screenshots (10 class folders under `train_images/`, 10,407 files, 781 MB):

* **10,407** labelled images, **10 classes**, no duplicated `image_id`.
* Columns: `image_id, label, variety, age` (age in days, 45-82, mean 64.0).
* Folder layout `train_images/<label>/<image_id>`; the pipeline cross-checks the CSV label against the folder.
* Kaggle's unlabeled `test_images` and `sample_submission.csv` are **not used** (no labels).

| Class | Images | Share |
|---|---:|---:|
| normal | 1,764 | 16.9 % |
| blast | 1,738 | 16.7 % |
| hispa | 1,594 | 15.3 % |
| dead_heart | 1,442 | 13.9 % |
| tungro | 1,088 | 10.5 % |
| brown_spot | 965 | 9.3 % |
| downy_mildew | 620 | 6.0 % |
| bacterial_leaf_blight | 479 | 4.6 % |
| bacterial_leaf_streak | 380 | 3.7 % |
| bacterial_panicle_blight | 337 | 3.2 % |

**Imbalance ratio 5.23 : 1** (largest / smallest class). Therefore accuracy alone is misleading; we report macro-F1 and per-class recall. Class weights are available (`--use-class-weights`) but off by default to stay faithful to the paper.

Varieties (10): ADT45 6,992; KarnatakaPonni 988; Ponni 657; AtchayaPonni 461; Zonal 399; AndraPonni 377; Onthanel 351; IR20 114; RR 36; Surya 32. ADT45 dominates (67 %).

Chart: `results/dataset_analysis/class_distribution.png`.

## To be filled by running the pipeline (not available when this document was written)
Original image resolution distribution, number of corrupted images, number of byte-identical duplicates and the exact split sizes are produced by `python -m scripts.prepare_data` and `python -m scripts.analyze_dataset` (`data/processed/image_index.csv`, `corrupted_images.csv`, `duplicate_images.csv`, `data/splits/split_summary.json`). Expected split with no removals: about 7,284 / 1,561 / 1,562 (train / val / test).

## Split and leakage control
* Stratified 70 / 15 / 15 by label, `random_state = 42`, ratios in `config.py`.
* Exactly the same split (same `split_metadata.csv` and `.npy` arrays) feeds both models.
* Leakage guards: unique `image_id`; MD5 hashing finds byte-identical files and drops later copies (`DROP_EXACT_DUPLICATES`); `assert_no_leakage` verifies no id/hash spans two splits.
* **Not detectable by us:** near-duplicates (several photos of the same plant/plot). These can inflate test scores; see limitations.
* Test set is touched only by `scripts.evaluate`, which refuses to overwrite existing test results without `--force`.
