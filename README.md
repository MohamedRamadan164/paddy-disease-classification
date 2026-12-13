[README.md](https://github.com/user-attachments/files/36297261/README.md)
# Paddy Disease CNN

Re-implementation of the CNN from **Sharma et al. (2022), "Plant Disease Diagnosis and Image Classification Using Deep Learning"** (*Computers, Materials & Continua* 71(2), pp. 2125–2140), applied to the **Kaggle Paddy Disease Classification** dataset (10 classes, 10,407 raw images / 10,333 deduplicated), compared with a simpler baseline CNN (and optional MobileNetV2 & Random Forest baselines).

> **Status.** Both the reproduced `paper_cnn` and `baseline_cnn` (seed 42) have been trained and evaluated on Kaggle GPU. Trained checkpoints live in `saved_models/`, and full metrics, confusion matrices, learning curves, and comparison tables live in `results/`.

## Headline Results (Held-out Test Set, n = 1,550)
| Source | Model / dataset | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---|---:|---:|---:|---:|
| Paper (reported) | Paper CNN — rice, 4 classes (Table 3) | 99.58 | 99.63 | 99.60 | 99.69 |
| Paper (reported) | Paper CNN — potato, 3 classes (Table 4) | 97.66 | 98.00 | 98.00 | 98.00 |
| **Ours (measured)** | **Reproduced paper CNN — Paddy (10 classes)** | **85.81** | **87.15** | **81.60** | **83.88** |
| **Ours (measured)** | **Baseline CNN — Paddy (10 classes)** | **34.45** | **24.81** | **25.76** | **23.98** |

*(Our Precision/Recall/F1 values are macro-averaged across all 10 classes. Weighted F1 for `paper_cnn` is **85.64%**.)*

## Project layout
```
paddy-cnn/
├── config.py                 all paths and hyper-parameters
├── utils/                    data_labeling, preprocessing, data_split, dataset, metrics, visualization, interpretability, seed, logging_utils
├── models/                   architecture_spec (pure Python), builder, paper_cnn, baseline_cnn, mobilenet_cnn
├── scripts/                  prepare_data, analyze_dataset, train, train_ml_baseline, evaluate, compare_results
├── app/streamlit_app.py      prediction demo with Grad-CAM & layer feature maps (Paper Fig. 6)
├── tests/                    unit tests (unittest/pytest)
├── notebooks/colab_run.ipynb run everything on Kaggle / Colab GPU
├── docs/                     paper analysis, dataset analysis, architecture, methodology, results, discussion, report, team template
├── presentation/             outline.md, slides.pptx
├── data/  results/  saved_models/   generated outputs
```

## Setup
Required packages are listed in `requirements.txt` (TensorFlow, OpenCV, scikit-learn, pandas, matplotlib, seaborn, tabulate, streamlit, python-pptx).

Dataset location: default is `D:\paddy-disease-classification` (containing `train.csv` and `train_images\<label>\...`). Override with `--dataset-dir` or `PADDY_DATASET_DIR`.

## Run (from the project root)
```powershell
python -m scripts.prepare_data --dataset-dir D:\paddy-disease-classification
python -m scripts.analyze_dataset --dataset-dir D:\paddy-disease-classification

python -m scripts.train --model paper_cnn
python -m scripts.train --model baseline_cnn

python -m scripts.evaluate --model paper_cnn
python -m scripts.evaluate --model baseline_cnn
python -m scripts.compare_results

# Optional scientific upgrades (same split):
python -m scripts.train_ml_baseline
python -m scripts.train --model mobilenet_v2 --learning-rate 1e-3
python -m scripts.evaluate --model mobilenet_v2
python -m scripts.train --model paper_cnn --run-name paper_cnn_aug_cw --augment --use-class-weights

streamlit run app/streamlit_app.py
python -m pytest            # or: python -m unittest discover -s tests -t .
```

Useful flags: `--seed`, `--epochs`, `--batch-size`, `--learning-rate`, `--dropout-rate`, `--use-class-weights`, `--augment`, `--run-name`, `--checkpoint last`. Any change from the paper's settings is recorded in `results/<model>/seed_<n>/run_config.json`.

**Hardware note.** The paper CNN needs roughly 10 GFLOPs per image per forward pass (~22.8 minutes for 30 epochs on Kaggle GPU). Native Windows TensorFlow (>= 2.11) has no GPU support, so use Kaggle/Colab (`notebooks/colab_run.ipynb`) or WSL2 for training; the Streamlit demo runs on CPU using the saved `.keras` checkpoints.

## Key implementation decisions (details in docs/)
* Figure 4 shapes are reproduced exactly (`128→126→124→24→22→20→18→3`, Flatten = `450`) with **valid padding**, verified by unit tests (`834,790` parameters).
* **Dropout rate is not given in the paper**; `0.5` is an explicit assumption (`config.PAPER_DROPOUT_RATE`).
* Paper settings kept: Adam `1e-4`, batch `32`, `30` epochs, sparse categorical cross-entropy. Only the output layer changes (`10` classes).
* Split `70/15/15` stratified (`7,233 / 1,550 / 1,550` after deduplication); both models use identical arrays. Kaggle's unlabeled test images are never used.
* Test set evaluated once per run (`evaluate` refuses to overwrite without `--force`; `--checkpoint last` writes `*_last.*` files alongside `best`).
* The paper itself has inconsistencies (e.g. its Figure 10 CNN matrix gives `96.5%` accuracy vs the reported `99.58%`); see `docs/paper_analysis.md`.
