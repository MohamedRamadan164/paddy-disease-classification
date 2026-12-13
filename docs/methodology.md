# Training and evaluation methodology

## Pipeline
1. `scripts.prepare_data` — reads `train.csv`, cross-checks folder labels, decodes every image (logging and excluding corrupted files), records original dimensions, Laplacian sharpness, mean brightness, MD5 checksum, and 64-bit perceptual `dHash`.
   * **Leakage & duplicate guards:** drops exact MD5 duplicates (`DROP_EXACT_DUPLICATES = True`) and logs perceptual near-duplicates (`dHash` Hamming distance ≤ 4 in `near_duplicate_images.csv`, optionally droppable via `--drop-near-duplicates`).
   * **Preprocessing modes (`--preprocess-mode`):**
     * `enhanced` (default for new runs): **CIE LAB CLAHE** luminance normalization (`clipLimit=2.0, tileGridSize=(8,8)`) to reduce harsh field sunlight/shadow variance without shifting leaf disease colors, followed by **aspect-ratio-preserving letterbox resize** to `128×128` RGB (`cv2.INTER_AREA`, border-median fill) so lesion geometry is not squashed.
     * `standard`: direct `128×128` RGB resize (`cv2.INTER_AREA`), matching the paper's minimal description (used by the existing `seed_42` Kaggle checkpoints).
   * Performs a stratified 70 / 15 / 15 split (`seed=42`), verifies zero ID/MD5 leakage across splits, and caches `uint8` `.npy` arrays plus `preprocess_mode` in `split_summary.json`.
2. Pixel normalization (`pixel / 255.0` → `[0, 1]`) is applied on the fly in `tf.data` and in `app/streamlit_app.py`, which reads `preprocess_config.json` from the checkpoint folder so inference preprocessing always matches training.
3. `scripts.train` — Adam (`lr = 1e-4`), `sparse_categorical_crossentropy`, batch size `32`, `30` epochs, fixed-seed shuffling. Saves `best.keras` (highest `val_accuracy`), `last.keras` (epoch 30), `history.csv/json`, `curves.png`, `preprocess_config.json`, and `run_config.json`. Optional `--augment` applies random horizontal/vertical flips and mild brightness/contrast jitter on training batches only.
4. `scripts.evaluate` — loads `best.keras` (or `--checkpoint last` for the paper's 30th-epoch check, written to `*_last.*`), predicts the test split once, and saves metrics, classification reports, confusion matrices, and predictions.
5. `scripts.compare_results` — builds the paper vs. reproduced CNN vs. baseline comparison tables and charts (`model_comparison.png`, `paper_vs_ours_detailed.png`).

## Paper-Aligned Hyperparameter Verification
All shared training hyperparameters match Sharma et al. (2022) across both `paper_cnn` and `baseline_cnn` so comparisons isolate architecture:

| Hyperparameter | Paper (Table 2 / Fig. 4 / Sec. 4) | `paper_cnn` (`config.py`) | `baseline_cnn` (`config.py`) | Status |
|---|---|---|---|---|
| Input shape | `128 × 128 × 3` | `128 × 128 × 3` | `128 × 128 × 3` | **Exact match** |
| Optimizer | `Adam` | `Adam` | `Adam` | **Exact match** |
| Learning rate | `0.0001` (`1e-4`) | `1e-4` | `1e-4` | **Exact match** |
| Loss function | `sparse_categorical_crossentropy` | `sparse_categorical_crossentropy` | `sparse_categorical_crossentropy` | **Exact match** |
| Batch size | `32` | `32` | `32` | **Exact match** |
| Epochs | `30` | `30` | `30` | **Exact match** |
| Activations | `ReLU` (hidden), `Softmax` (output) | `ReLU`, `Softmax` | `ReLU`, `Softmax` | **Exact match** |
| Metrics | `accuracy` | `accuracy` | `accuracy` | **Exact match** |
| Dropout rate | Layer present, rate not stated | `0.5` (assumed) | `0.5` (aligned; prior `seed_42` baseline used `0.3`) | **Aligned** |
| Class weights / Aug | None reported | `False` / `False` (default) | `False` / `False` (default) | **Exact match** |
| Data split | 80:20 (Potato also mentions 900/300/300) | 70 / 15 / 15 stratified | 70 / 15 / 15 stratified | Course rule (held-out test + val) |

## Reproducibility & Evaluation
`keras.utils.set_random_seed(seed)` seeds Python, NumPy, and TensorFlow; the split seed is stored in `split_summary.json`. Multi-seed runs (`--seed 1/2/3`) are aggregated as `mean ± std` by `compare_results`. Evaluation reports accuracy, confusion matrices (counts and row-normalised), per-class P/R/F1/support, macro averages, and weighted averages (`zero_division=0`).
