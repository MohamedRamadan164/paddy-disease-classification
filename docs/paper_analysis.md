# Research paper analysis

**Citation.** R. Sharma, A. Singh, Kavita, N. Z. Jhanjhi, M. Masud, E. S. Jaha, S. Verma, "Plant Disease Diagnosis and Image Classification Using Deep Learning," *Computers, Materials & Continua*, vol. 71, no. 2, pp. 2125-2140, 2022. DOI 10.32604/cmc.2022.020017.

## What the paper does
| Item | Paper |
|---|---|
| Task | Multi-class image classification of plant leaf diseases |
| Data | Rice leaf images (Sethy, Mendeley Data): 4 classes - bacterial blight, blast, brown spot, tungro. Potato leaf images: 3 classes - early blight, late blight, healthy (1,500 images) |
| Preprocessing | Resize to 128 x 128 (Section 3.1). Nothing else is stated |
| Model | 16-layer CNN (Figure 4): 5 Conv, 3 BatchNorm, 2 MaxPool, Flatten, 4 Dense, 1 Dropout |
| Training (Table 2) | Adam, lr = 0.0001, sparse categorical cross-entropy, batch 32, 30 epochs, metric: accuracy, ReLU + Softmax |
| Hardware | Google Colab, Tesla P100 16 GB, Python 3.7.10 |
| Reported results | Rice: accuracy 99.58, precision 99.63, recall 99.6, F1 99.69 (Table 3). Potato: 97.66 / 98 / 98 / 98 (Table 4). Baselines SVM, KNN, Decision Tree, Random Forest all lower |

## Architecture verification (Figure 4)
Figure 4 gives layer order and output shapes, which let us verify and infer details:

| Detail | Status | Evidence / decision |
|---|---|---|
| Layer order and filter counts (200, 180, 140, 100, 50) | **Stated** | Figure 4 |
| Kernel size 3 x 3 | **Inferred from shapes** | 128 -> 126 -> 124 ... each conv removes 2 px |
| Padding | **Not stated; inferred "valid"** | Only "valid" reproduces 128 -> 126 -> 124 -> 24 -> 22 -> 20 -> 18 -> 3 |
| Pooling 5 x 5, stride 5 | **Stated by the task description, consistent with Figure 4** | floor((124-5)/5)+1 = 24 and floor((18-5)/5)+1 = 3 |
| Flatten = 450 | **Consistent** | 3 x 3 x 50 = 450. No inconsistency was found, so no change was needed |
| Dense 180 / 100 / 50, then Dropout, then output | **Stated** | Figure 4 |
| Activations | **Stated (Table 2): ReLU, Softmax** | Placement is not drawn. We apply ReLU in every Conv2D and hidden Dense layer |
| Dropout rate | **NOT stated anywhere** | We use **0.5 as an explicit assumption** (`config.PAPER_DROPOUT_RATE`, `--dropout-rate`) |
| Weight initialisation, BN settings, normalisation of pixels, augmentation | **Not stated** | Keras defaults; pixel / 255; no augmentation |
| Output layer | 3 units in Figure 4 (potato) | **Only change: 10 units** for Paddy |

Our unit test `tests/test_architecture_spec.py` checks every layer shape against Figure 4. Parameter count with 10 output classes: **834,790** (833,750 trainable + 1,040 non-trainable).

## Inconsistencies and weaknesses found in the paper
These matter for the discussion of why our numbers differ. Items marked (*) were read from rendered figures; please double-check them in the PDF.

1. **Confusion matrix vs. Table 3 (*).** Figure 10 (CNN, rice) reads `[293 2 0 2; 0 208 2 0; 5 0 225 8; 0 14 0 188]`. That is 947 images with 914 correct = **96.5 %**, not 99.58 %.
2. **F1 above both precision and recall.** Table 3 reports precision 99.63, recall 99.6 but F1 99.69; a harmonic mean cannot exceed both.
3. **Wrong formulas.** Eq. (5) defines Precision = TP / (TP + FN) - that is recall. Eq. (6) mixes "sensitivity" and "precision".
4. **Dataset counts.** Table 1: rice total 5,932 but train 3,785 + test 947 = 4,732. Text: "X(1200...), y = (900)" is inconsistent.
5. **Validation vs. test confusion.** Figure 7 legend says "Validation", Figure 8 says "Test"; the text says 98.63 % at epoch 18 (rice) while Table 3 reports 99.58 %. It is unclear which split produced the headline numbers - likely the test split was also used to monitor training.
6. **Random Forest and Decision Tree confusion matrices in Figure 10 look identical (*).**
7. **No variance information.** One run, no seeds, no confidence intervals.
8. **Easy datasets.** Rice (Sethy) images are close-up leaves on plain backgrounds with 4 classes; Paddy images are field photos with 10 classes and heavy imbalance, so a lower score is expected.
9. Section 3.2 says "5 full connection layers"; Figure 4 shows 4 Dense layers plus a Dropout layer.
10. Figure 3 shows leaves with a blue-green cast, typical of BGR images displayed as RGB, suggesting OpenCV loading. This does not affect learning from scratch.

## Course-guideline compliance of the paper (Section 4 of the guidelines)
Published 2022 (>= 2019); trains its own model; gives layers, input shape, loss, optimiser, lr, batch, epochs; public dataset; trainable on a free GPU. Dropout rate and padding are the only gaps.
