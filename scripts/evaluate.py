import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import config
from utils import data_split, dataset, metrics, visualization
from utils.logging_utils import setup_logging

logger = logging.getLogger("evaluate")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=config.ALL_MODEL_NAMES, required=True)
    p.add_argument("--run-name", type=str, default=None, help="optional folder name under results/ & saved_models/")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--checkpoint", choices=("best", "last"), default="best",
                   help="best = highest validation accuracy (selected on validation only); last = final epoch")
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--force", action="store_true", help="overwrite existing test results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_name = args.run_name or args.model
    run_dir = config.RESULTS_DIR / out_name / f"seed_{args.seed}"
    model_path = config.MODELS_DIR / out_name / f"seed_{args.seed}" / f"{args.checkpoint}.keras"
    suffix = "" if args.checkpoint == "best" else f"_{args.checkpoint}"
    setup_logging(run_dir / f"evaluate{suffix}.log")

    run_cfg_path = run_dir / "run_config.json"
    if not run_cfg_path.is_file() or not model_path.is_file():
        logger.error("No trained model found (%s). Run scripts.train first.", model_path)
        raise SystemExit(1)
    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
    if run_cfg.get("status") != "completed" or run_cfg.get("debug_subset"):
        logger.error("Training status is '%s' (debug subset: %s). Refusing to evaluate an incomplete/debug run.",
                     run_cfg.get("status"), run_cfg.get("debug_subset"))
        raise SystemExit(1)
    out_json = run_dir / f"test_metrics{suffix}.json"
    if out_json.exists() and not args.force:
        logger.error("%s exists. The test set should be used once; pass --force to overwrite.", out_json)
        raise SystemExit(1)

    from tensorflow import keras

    mapping = data_split.load_class_mapping(config.SPLITS_DIR)
    names = data_split.class_names_in_order(mapping)
    x_test, y_test = dataset.load_split_arrays("test", config.PROCESSED_DIR)
    model = keras.models.load_model(str(model_path))
    probs = model.predict(dataset.make_tf_dataset(x_test, y_test, args.batch_size), verbose=0)
    y_pred = np.argmax(probs, axis=1)

    result = metrics.compute_metrics(y_test, y_pred, names)
    result.update({"model": out_name, "arch": args.model, "seed": args.seed, "checkpoint": args.checkpoint, "split": "test"})
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (run_dir / f"classification_report{suffix}.txt").write_text(metrics.format_report(result), encoding="utf-8")
    pd.DataFrame(result["per_class"]).T.to_csv(run_dir / f"per_class_metrics{suffix}.csv")
    pd.DataFrame(result["confusion_matrix"], index=names, columns=names).to_csv(run_dir / f"confusion_matrix{suffix}.csv")
    pd.DataFrame({"y_true": [names[i] for i in y_test], "y_pred": [names[i] for i in y_pred],
                  "confidence": probs.max(axis=1)}).to_csv(run_dir / f"test_predictions{suffix}.csv", index=False)
    title = f"{out_name} ({args.checkpoint}) - test confusion matrix"
    visualization.plot_confusion_matrix(result["confusion_matrix"], names, run_dir / f"confusion_matrix{suffix}.png", False, title)
    visualization.plot_confusion_matrix(result["confusion_matrix"], names, run_dir / f"confusion_matrix_normalized{suffix}.png", True, title)

    print(metrics.format_report(result))
    logger.info("Test accuracy: %.4f | macro-F1: %.4f", result["accuracy"], result["macro_avg"]["f1"])


if __name__ == "__main__":
    main()
