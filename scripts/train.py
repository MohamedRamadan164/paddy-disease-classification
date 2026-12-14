"""Stage 2: train one model on the prepared split.

    python -m scripts.train --model paper_cnn
    python -m scripts.train --model baseline_cnn --seed 7
    python -m scripts.train --model paper_cnn --epochs 1 --max-train-samples 256   # smoke test

Outputs
  saved_models/<model>/seed_<n>/best.keras, last.keras, class_mapping.json
  results/<model>/seed_<n>/history.csv, history.json, curves.png, run_config.json
"""
import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import config
from models import build_model
from utils import data_split, dataset, visualization
from utils.logging_utils import setup_logging
from utils.seed import set_global_seed

logger = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=config.MODEL_NAMES, required=True)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--learning-rate", type=float, default=None, help="default: 1e-4 (paper)")
    p.add_argument("--dropout-rate", type=float, default=None, help="default from config.py")
    p.add_argument("--use-class-weights", action="store_true", default=config.USE_CLASS_WEIGHTS)
    p.add_argument("--augment", action="store_true", default=config.AUGMENT_TRAIN, help="random horizontal flip")
    p.add_argument("--max-train-samples", type=int, default=None, help="debug only: random training subset")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = config.RESULTS_DIR / args.model / f"seed_{args.seed}"
    model_dir = config.MODELS_DIR / args.model / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "train.log")

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError:
        logger.error("TensorFlow is not installed. Install the packages in requirements.txt.")
        raise SystemExit(1)

    set_global_seed(args.seed)
    lr = args.learning_rate or (config.LEARNING_RATE if args.model == "paper_cnn" else config.BASELINE_LEARNING_RATE)

    try:
        mapping = data_split.load_class_mapping(config.SPLITS_DIR)
        x_train, y_train = dataset.load_split_arrays("train", config.PROCESSED_DIR)
        x_val, y_val = dataset.load_split_arrays("val", config.PROCESSED_DIR)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    summary = json.loads((config.SPLITS_DIR / "split_summary.json").read_text(encoding="utf-8"))
    if summary["image_size"] != config.IMAGE_SIZE or x_train.shape[1:] != config.INPUT_SHAPE:
        logger.error("Cached data has shape %s but config expects %s. Re-run prepare_data.", x_train.shape[1:], config.INPUT_SHAPE)
        raise SystemExit(1)
    x_train, y_train = dataset.subsample(x_train, y_train, args.max_train_samples, args.seed)
    logger.info("Train %s | Val %s | classes: %d", x_train.shape, x_val.shape, len(mapping))
    if args.max_train_samples:
        logger.warning("DEBUG RUN with %d training samples - results are NOT comparable.", len(x_train))

    train_ds = dataset.make_tf_dataset(x_train, y_train, args.batch_size, shuffle=True, seed=args.seed, augment=args.augment)
    val_ds = dataset.make_tf_dataset(x_val, y_val, args.batch_size)
    class_weight = dataset.compute_class_weights(y_train) if args.use_class_weights else None

    model = build_model(args.model, num_classes=len(mapping), dropout_rate=args.dropout_rate)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss=config.LOSS, metrics=config.METRICS)
    model.summary(print_fn=logger.info)

    best_path, last_path = model_dir / "best.keras", model_dir / "last.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(best_path), monitor=config.CHECKPOINT_MONITOR, mode="max", save_best_only=True),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]

    run_config = {
        "model": args.model, "seed": args.seed, "epochs_requested": args.epochs, "batch_size": args.batch_size,
        "learning_rate": lr, "optimizer": "Adam", "loss": config.LOSS,
        "dropout_rate": args.dropout_rate if args.dropout_rate is not None else
        (config.PAPER_DROPOUT_RATE if args.model == "paper_cnn" else config.BASELINE_DROPOUT_RATE),
        "class_weights": bool(class_weight), "augmentation": args.augment,
        "n_train": int(len(x_train)), "n_val": int(len(x_val)), "debug_subset": args.max_train_samples,
        "num_parameters": int(model.count_params()), "tensorflow": tf.__version__,
        "started": datetime.now().isoformat(timespec="seconds"), "status": "running",
    }
    start = time.time()
    status = "completed"
    try:
        model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, class_weight=class_weight)
    except KeyboardInterrupt:
        status = "interrupted"
        logger.warning("Training interrupted by user.")
    except tf.errors.ResourceExhaustedError:
        status = "failed_out_of_memory"
        logger.error("Out of memory. Retry with a smaller --batch-size (documented deviation) or use a GPU.")
    except Exception:
        status = "failed"
        logger.exception("Training failed.")

    run_config["status"] = status
    run_config["duration_seconds"] = round(time.time() - start, 1)
    history_csv = run_dir / "history.csv"
    if history_csv.is_file() and history_csv.stat().st_size > 0:
        history = pd.read_csv(history_csv)
        run_config["epochs_completed"] = int(len(history))
        run_config["best_epoch"] = int(history["val_accuracy"].idxmax()) + 1
        run_config["best_val_accuracy"] = float(history["val_accuracy"].max())
        (run_dir / "history.json").write_text(json.dumps(history.to_dict(orient="list"), indent=2), encoding="utf-8")
        visualization.plot_training_curves(history, run_dir / "curves.png", f"{args.model} (seed {args.seed})")
    if status == "completed" and run_config.get("epochs_completed") == args.epochs:
        model.save(str(last_path))
        (model_dir / "class_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    else:
        run_config["status"] = status if status != "completed" else "incomplete"
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    logger.info("Run status: %s | saved to %s", run_config["status"], run_dir)
    if run_config["status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
