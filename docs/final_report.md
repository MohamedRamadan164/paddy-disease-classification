# Final Report - Paddy Disease Classification with a Re-implemented CNN

## Cover sheet
| | |
|---|---|
| Faculty | *(fill in)* |
| Course | *(fill in)* |
| Team number | *(fill in)* |
| Members (name - ID) | *(fill in from `team_contribution.md`)* |

## 1. The paper
R. Sharma, A. Singh, Kavita, N. Z. Jhanjhi, M. Masud, E. S. Jaha, and S. Verma, *"Plant Disease Diagnosis and Image Classification Using Deep Learning,"* *Computers, Materials & Continua (CMC)*, vol. 71, no. 2, pp. 2125–2140, 2022 (DOI: `10.32604/cmc.2022.020017`).

* **Task:** Multi-class plant leaf disease classification from RGB images.
* **Data:** Sethy rice leaf dataset (4 classes: bacterial blight, blast, brown spot, tungro; 5,932 total listed in text, 3,785 train / 947 test in Table 1) and a potato leaf dataset (3 classes: early blight, late blight, healthy; 1,500 images, 1,200 train / 300 test), resized to `128×128`, 80:20 split.
* **Model:** 16-layer CNN (Figure 4): 5 `Conv2D` layers (200, 180, 140, 100, 50 filters, `3×3`), 3 `BatchNormalization` layers, 2 `MaxPooling2D` layers (`5×5`, stride 5), `Flatten` (450), 3 hidden `Dense` layers (180, 100, 50), `Dropout`, and `Dense` Softmax output.
* **Training (Table 2):** Adam (`lr = 0.0001`), `sparse_categorical_crossentropy`, batch size `32`, `30` epochs, ReLU + Softmax, accuracy metric.
* **Reported results:** Rice: **99.58%** accuracy (Table 3); Potato: **97.66%** accuracy (Table 4), outperforming SVM, KNN, Decision Tree, and Random Forest. Critical inconsistencies found in the paper (e.g., Fig. 10 matrix = 96.5% vs. 99.58%, F1 > both P & R, Eq. 5 formula error) are documented in [paper_analysis.md](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/docs/paper_analysis.md).

## 2. The new dataset
**Paddy Disease Classification (Kaggle):** <https://www.kaggle.com/competitions/paddy-disease-classification> (completely distinct from both Sethy rice and potato datasets).

* **Raw dataset:** **10,407** labelled field images across **10 classes** (`normal` 1,764; `blast` 1,738; `hispa` 1,594; `dead_heart` 1,442; `tungro` 1,088; `brown_spot` 965; `downy_mildew` 620; `bacterial_leaf_blight` 479; `bacterial_leaf_streak` 380; `bacterial_panicle_blight` 337), imbalance ratio **5.23 : 1**, 10 rice varieties (`ADT45` 67.2%), plant age 45–82 days.
* **Deduplicated & split counts:** After removing 74 duplicate/unreadable files during `prepare_data`, **10,333** unique valid images were split stratified 70 / 15 / 15 (seed 42): **7,233 train / 1,550 validation / 1,550 test**.

## 3. Preprocessing
Decode and validate every image from original files (excluding corrupted files), compute MD5 checksums to drop exact duplicates, log perceptual `dHash` near-duplicates (`near_duplicate_images.csv`) and image sharpness/brightness stats, cross-check `train.csv` labels against folder names, resize to `128×128` RGB, scale pixels to `[0, 1]`, perform stratified 70/15/15 splitting with leakage assertions, and cache `uint8` `.npy` arrays ([methodology.md](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/docs/methodology.md)). The pipeline supports `standard` (direct `INTER_AREA` resize, used by the `seed_42` Kaggle run) and `enhanced` (**CIE LAB CLAHE** lighting normalization + aspect-ratio-preserving letterbox resize, now default for new runs) alongside richer training-time augmentations (`--augment`).

## 4. The model & Hyperparameter Alignment
* **Paper CNN (`paper_cnn`):** Exact layer-by-layer reproduction of Figure 4 ([architecture.md](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/docs/architecture.md)), **834,790** parameters (`833,750` trainable + `1,040` non-trainable BN stats). Verified by unit tests (`128→126→124→24→22→20→18→3`, Flatten = 450) with `valid` padding (inferred from shapes) and `0.5` dropout (explicit assumption). Only the output layer changes from 3/4 units to **10** units.
* **Simpler Baseline (`baseline_cnn`):** 3 Conv–Pool blocks (`32→64→128`, `3×3` same padding, `2×2` max pool), `GlobalAveragePooling2D`, `Dense(64)`, `Dropout`, `Dense(10)` softmax (**102,154** parameters, ~8× smaller, no BatchNorm).
* **Paper-aligned hyperparameters:** Both models share the paper's exact training settings (`Adam`, `lr = 1e-4`, `sparse_categorical_crossentropy`, `batch_size = 32`, `epochs = 30`, `ReLU`/`Softmax`, `accuracy`), and `BASELINE_DROPOUT_RATE` in `config.py` is now aligned to `0.5` (`PAPER_DROPOUT_RATE`) as well (the prior Kaggle baseline run used `0.3`).

## 5. Test results (Held-out Test Split, n = 1,550)
*(Source: [comparison_table.md](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/results/comparison/comparison_table.md) and [results_comparison.md](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/docs/results_comparison.md); our P/R/F1 are macro-averaged across all 10 classes.)*

| Source | Model / dataset | Runs | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---|---:|---:|---:|---:|
| Paper (reported, Table 3) | Paper CNN — rice, 4 classes | - | 99.58 | 99.63 | 99.60 | 99.69 |
| Paper (Fig. 10 matrix*) | Paper CNN — rice, 4 classes (recomputed) | - | 96.52 | 96.31 | 96.33 | 96.28 |
| Paper (reported, Table 4) | Paper CNN — potato, 3 classes | - | 97.66 | 98.00 | 98.00 | 98.00 |
| **Ours (measured)** | **Reproduced paper CNN — Paddy (10 classes)** | **1** | **85.81** | **87.15** | **81.60** | **83.88** |
| **Ours (measured)** | **Baseline CNN — Paddy (10 classes)** | **1** | **34.45** | **24.81** | **25.76** | **23.98** |

* **Gap vs. Paper:** Our `paper_cnn` achieves **85.81%** accuracy (`-13.77 pp` vs. Table 3, `-10.71 pp` vs. the paper's recomputed Fig. 10 confusion matrix, and `-11.85 pp` vs. Table 4 potato) while beating `baseline_cnn` by **`+51.36 pp`** accuracy and **`+59.90 pp`** macro-F1.
* **Training behaviour:** `paper_cnn` converged in `1,370.6 s` (~22.8 min) on Kaggle GPU, reaching best validation accuracy **87.03%** at epoch 24 (epoch 30: train `94.87%`, val `85.29%`). `baseline_cnn` ran in `149.9 s` (~2.5 min), reaching best validation accuracy **32.84%** at epoch 30 (train `31.78%`, train loss `1.89`, val loss `1.84`).
* **Shared rice classes (`paper_cnn`):** Across the 4 rice diseases also present in the paper, our F1 scores are `blast` **86.48%** (`93.82%` recall), `brown_spot` **83.08%**, `tungro` **81.15%**, and `bacterial_leaf_blight` **66.14%** (`59.15%` recall, n=71). Overall strongest class is `dead_heart` (**93.65%** F1).
* **Figures:**
  * [model_comparison.png](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/results/comparison/model_comparison.png) and [paper_vs_ours_detailed.png](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/results/comparison/paper_vs_ours_detailed.png)
  * `paper_cnn` curves & confusion matrix: [curves.png](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/results/paper_cnn/seed_42/curves.png), [confusion_matrix_normalized.png](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/results/paper_cnn/seed_42/confusion_matrix_normalized.png)
  * `baseline_cnn` curves & confusion matrix: [curves.png](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/results/baseline_cnn/seed_42/curves.png), [confusion_matrix_normalized.png](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/results/baseline_cnn/seed_42/confusion_matrix_normalized.png)

## 6. Discussion
1. **Paper CNN vs. Paper's Reported Numbers (85.81% vs. 99.58% / 97.66%):** The ~13.8 percentage-point gap is expected and explained by: (a) **10 fine-grained classes vs. 4/3 classes** (e.g., `tungro` confused 14% with `blast`, `hispa` 10% with `normal`), (b) **uncontrolled field photos** across 10 varieties and ages vs. uniform plain-background lab shots, (c) **5.23:1 class imbalance** causing macro recall (`81.60%`) to lag accuracy (`85.81%`) and dragging down `bacterial_leaf_blight` (`59.15%` recall), (d) **~9.6% overfitting** by epoch 30 (`94.87%` train vs. `85.29%` val) due to no data augmentation, (e) **128×128 down-scaling + 5×5 pooling** erasing fine lesions, and (f) **strict held-out testing** vs. the paper's unclear validation/test protocol (where Fig. 10 yields `96.5%` instead of `99.58%`).
2. **Paper CNN vs. Simpler Baseline (85.81% vs. 34.45%):** `baseline_cnn` underfit severely (`31.78%` train acc, `0.00` F1 on three classes). Without `BatchNormalization`, Adam at `1e-4` does not converge within 30 epochs (loss still dropping linearly at `1.89`), and `GlobalAveragePooling2D` over `16×16` maps averages out localized disease spots. `paper_cnn`'s 3 BatchNorm layers and higher spatial/channel capacity enabled rapid convergence under identical optimization settings.

See [discussion_and_limitations.md](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/docs/discussion_and_limitations.md) for full details and limitations.

## 7. What each member did
See [team_contribution.md](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/docs/team_contribution.md).

## 8. Bonus & Enhancements Implemented
* **Interactive Demo with Interpretability ([app/streamlit_app.py](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/app/streamlit_app.py)):** Predicts rice leaf disease with confidence warnings, **Grad-CAM** lesion localization overlays, and **intermediate layer activation maps** mirroring Figure 6 of the paper ([utils/interpretability.py](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/utils/interpretability.py)).
* **Optional Ablation & Bonus Baselines Ready in Code:** Added pretrained `MobileNetV2` ([models/mobilenet_cnn.py](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/models/mobilenet_cnn.py)), traditional ML `RandomForest` baseline ([scripts/train_ml_baseline.py](file:///c:/Users/nours/Downloads/deep_learning/paddy-cnn/paddy-cnn/scripts/train_ml_baseline.py)), and `--run-name` / `--augment` / `--use-class-weights` support in `scripts/train.py`.
