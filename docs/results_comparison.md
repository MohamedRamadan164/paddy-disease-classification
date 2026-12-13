# Results comparison: Paper vs. Our Re-implementation

> **STATUS: Completed (seed 42).** Both `paper_cnn` and `baseline_cnn` were trained for 30 epochs on Kaggle GPU with the paper's optimizer/loss/batch/epoch settings and evaluated once on the held-out 1,550-image Paddy test split.

## 1. Overall Metrics Comparison (percent)
Generated files: `results/comparison/comparison_table.md`, `results/comparison/model_comparison.png`, `results/comparison/paper_vs_ours_detailed.png`.

| Source | Model / dataset | Classes | Accuracy | Precision | Recall | F1 | Gap vs. Paper Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| Paper (Table 3) | Paper CNN — Sethy Rice | 4 | 99.58 | 99.63 | 99.60 | 99.69 | — |
| Paper (Fig. 10*) | Paper CNN — Sethy Rice (recomputed matrix) | 4 | 96.52 | 96.31 | 96.33 | 96.28 | `-3.06 pp` vs Table 3 |
| Paper (Table 4) | Paper CNN — Potato Leaf | 3 | 97.66 | 98.00 | 98.00 | 98.00 | — |
| **Ours (measured)** | **Reproduced `paper_cnn` — Paddy** | **10** | **85.81** | **87.15** | **81.60** | **83.88** | **`-13.77 pp` vs Table 3 / `-10.71 pp` vs Fig. 10** |
| **Ours (measured)** | **Simpler `baseline_cnn` — Paddy** | **10** | **34.45** | **24.81** | **25.76** | **23.98** | **`-51.36 pp` vs our `paper_cnn`** |

*\*Note: Recomputing the paper's Figure 10 (`CNN model at 30th epoch`, 914/947 correct) yields **96.52%** accuracy and **96.28%** macro-F1, not the 99.58% reported in Table 3 (see `paper_analysis.md`). Our Precision, Recall, and F1 are **macro-averaged** across all 10 Paddy classes (`weighted_avg` for `paper_cnn`: Precision `86.30%`, Recall `85.81%`, F1 `85.64%`).*

## 2. Shared Rice Disease Classes (Paper vs. Ours)
The paper's Sethy rice dataset contains **4 diseases** (`bacterial_blight`, `blast`, `brown_spot`, `tungro`), all of which also appear inside our 10-class Kaggle Paddy dataset:

| Shared Rice Disease | Our `paper_cnn` Precision | Our `paper_cnn` Recall | Our `paper_cnn` F1 | Test Support | Paper Fig. 10 (4-class range) |
|---|---:|---:|---:|---:|---|
| `blast` | 80.20% | 93.82% | **86.48%** | 259 | 94.00% – 98.49% F1 across the 4 classes (labels 0–3 unnamed in Fig. 10) |
| `brown_spot` | 92.31% | 75.52% | **83.08%** | 143 | |
| `tungro` | 84.11% | 78.40% | **81.15%** | 162 | |
| `bacterial_leaf_blight` | 75.00% | 59.15% | **66.14%** | 71 | |

* **Key observation:** Even on the exact same 4 rice diseases, Paddy performance drops from `96.52%` (Fig. 10) / `99.58%` (Table 3) to `66.14%–86.48%` F1 because Paddy adds 6 competing classes (causing e.g. `tungro` → `blast` 14% and `bacterial_leaf_blight` → `blast`/`hispa`/`normal` confusions), cluttered field backgrounds, and `5.23:1` class imbalance (`bacterial_leaf_blight` has only 71 test images).

## 3. Training & Architecture Comparison (30 epochs, Adam `lr = 1e-4`, batch `32`)
| Metric | Paper (Rice, Fig. 7 / Sec. 4) | Ours `paper_cnn` (Paddy) | Ours `baseline_cnn` (Paddy) |
|---|---:|---:|---:|
| Parameters | ~834k (3/4 outputs) | 834,790 | 102,154 |
| Duration (GPU) | Not reported | 1,370.6 s (~22.8 min) | 149.9 s (~2.5 min) |
| Peak Validation / Monitored Acc | 98.63% (epoch 18) | 87.03% (epoch 24) | 32.84% (epoch 30) |
| Epoch 30 Train vs. Val Acc | ~99%+ / ~99% | 94.87% / 85.29% (`+9.58 pp` gap) | 31.78% / 32.84% (underfitting) |
| Test Accuracy | 99.58% (Table 3) / 96.52% (Fig. 10) | **85.81%** (`best.keras`) | **34.45%** (`best.keras`) |

## 4. Full Per-Class Test Breakdown (Ours, n = 1,550)
| Class | Support | `paper_cnn` P | `paper_cnn` R | `paper_cnn` F1 | `baseline_cnn` F1 |
|---|---:|---:|---:|---:|---:|
| `dead_heart` | 214 | 94.31% | 92.99% | **93.65%** | 42.29% |
| `bacterial_leaf_streak` | 57 | 94.23% | 85.96% | **89.91%** | 0.00% |
| `hispa` | 239 | 89.32% | 87.45% | **88.37%** | 26.47% |
| `blast` | 259 | 80.20% | 93.82% | **86.48%** | 41.71% |
| `normal` | 262 | 79.68% | 94.27% | **86.36%** | 43.84% |
| `brown_spot` | 143 | 92.31% | 75.52% | **83.08%** | 32.84% |
| `downy_mildew` | 92 | 91.89% | 73.91% | **81.93%** | 0.00% |
| `bacterial_panicle_blight` | 51 | 90.48% | 74.51% | **81.72%** | 37.04% |
| `tungro` | 162 | 84.11% | 78.40% | **81.15%** | 15.57% |
| `bacterial_leaf_blight` | 71 | 75.00% | 59.15% | **66.14%** | 0.00% |

## Key Artifacts
* Overall & detailed comparisons: `results/comparison/model_comparison.png`, `results/comparison/paper_vs_ours_detailed.png`
* Learning curves: `results/paper_cnn/seed_42/curves.png`, `results/baseline_cnn/seed_42/curves.png`
* Confusion matrices: `results/paper_cnn/seed_42/confusion_matrix_normalized.png`, `results/baseline_cnn/seed_42/confusion_matrix_normalized.png`
