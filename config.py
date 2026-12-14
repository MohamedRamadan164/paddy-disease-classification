"""Central configuration for the Paddy Disease CNN project.

Every setting lives here: paths, data settings, and the training
hyper-parameters. Nothing in utils/, models/ or scripts/ hardcodes a path or a
hyper-parameter. Values can be overridden on the command line (see scripts/).
"""
import os
from pathlib import Path

# =========================
# Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent

# Location of the Kaggle "Paddy Disease Classification" download.
# Override with the PADDY_DATASET_DIR environment variable or --dataset-dir.
# Expected layout:  <DATASET_ROOT>/train.csv  and  <DATASET_ROOT>/train_images/<label>/<image_id>
DATASET_ROOT = Path(os.environ.get("PADDY_DATASET_DIR", r"D:\paddy-disease-classification"))
TRAIN_CSV_NAME = "train.csv"
TRAIN_IMAGES_DIRNAME = "train_images"

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"          # split metadata + class mapping (small, reproducible)
PROCESSED_DIR = DATA_DIR / "processed"    # resized uint8 arrays (large, git-ignored)
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "saved_models"
LOGS_DIR = PROJECT_ROOT / "logs"

# =========================
# Data
# =========================
IMAGE_SIZE = 128                 # paper, Section 3.1: all images resized to 128 x 128
NUM_CHANNELS = 3
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS)
PIXEL_SCALE = 255.0              # normalisation: pixel / 255 -> [0, 1] (paper does not state one)

SEED = 42
TRAIN_RATIO = 0.70               # the course guidelines require train / validation / test
VAL_RATIO = 0.15
TEST_RATIO = 0.15
DROP_EXACT_DUPLICATES = True     # remove byte-identical files before splitting (leakage guard)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# =========================
# Training (paper, Table 2 and Section 4)
# =========================
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4
LOSS = "sparse_categorical_crossentropy"
METRICS = ["accuracy"]
CHECKPOINT_MONITOR = "val_accuracy"   # best checkpoint selected on validation data only
USE_CLASS_WEIGHTS = False             # paper uses none; keep off for a faithful reproduction
AUGMENT_TRAIN = False                 # paper reports no augmentation

# NOT SPECIFIED IN THE PAPER. Figure 4 shows a Dropout layer without a rate and the text
# gives none. 0.5 is our assumption (the common Keras/Dropout default choice). It is
# configurable via --dropout-rate and is documented as an assumption in docs/.
PAPER_DROPOUT_RATE = 0.5

# Baseline: a deliberately smaller CNN. Same optimiser / batch size / epochs by default
# so that the comparison isolates the architecture.
BASELINE_DROPOUT_RATE = 0.3
BASELINE_LEARNING_RATE = LEARNING_RATE

MODEL_NAMES = ("paper_cnn", "baseline_cnn")

# =========================
# Reference numbers REPORTED BY THE PAPER (not produced by this project)
# Source: Sharma et al. (2021), CMC 71(2), Tables 3 and 4. Values in percent.
# =========================
PAPER_REPORTED = {
    "Paper CNN - rice, 4 classes (Table 3)": {
        "accuracy": 99.58, "precision": 99.63, "recall": 99.60, "f1": 99.69,
    },
    "Paper CNN - potato, 3 classes (Table 4)": {
        "accuracy": 97.66, "precision": 98.00, "recall": 98.00, "f1": 98.00,
    },
}
