import json
import logging

import numpy as np
import pandas as pd

import config
from utils import visualization
from utils.logging_utils import setup_logging

logger = logging.getLogger("compare_results")
OUT = config.RESULTS_DIR / "comparison"
LABELS = {
    "paper_cnn": "Reproduced paper CNN - Paddy (ours)",
    "baseline_cnn": "Baseline CNN - Paddy (ours)",
    "mobilenet_v2": "MobileNetV2 (pretrained) - Paddy (ours)",
    "ml_random_forest": "Random Forest (ML baseline) - Paddy (ours)",
}


def collect(model: str) -> pd.DataFrame:
    rows = []
    model_dir = config.RESULTS_DIR / model
    if not model_dir.is_dir():
        return pd.DataFrame(rows)
    for f in sorted(model_dir.glob("seed_*/test_metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        rows.append({"seed": m["seed"], "accuracy": 100 * m["accuracy"], "precision": 100 * m["macro_avg"]["precision"],
                     "recall": 100 * m["macro_avg"]["recall"], "f1": 100 * m["macro_avg"]["f1"],
                     "weighted_f1": 100 * m["weighted_avg"]["f1"]})
    return pd.DataFrame(rows)


def fmt(df: pd.DataFrame, col: str) -> str:
    if df.empty:
        return "NOT RUN"
    if len(df) == 1:
        return f"{df[col].iloc[0]:.2f}"
    return f"{df[col].mean():.2f} ± {df[col].std(ddof=1):.2f}"


def main() -> None:
    setup_logging(config.LOGS_DIR / "compare_results.log")
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["accuracy", "precision", "recall", "f1"]
    rows, plot_rows = [], {}
    for name, vals in {**config.PAPER_REPORTED, **config.PAPER_FIG10_RICE}.items():
        rows.append({"Source": "PAPER (reference)", "Model / dataset": name, "Runs": "-",
                     **{c.capitalize(): f"{vals[c]:.2f}" for c in cols}})
        if name in config.PAPER_REPORTED:
            plot_rows[name] = {c.capitalize(): vals[c] for c in cols}

    extra_models = [
        d.name for d in sorted(config.RESULTS_DIR.iterdir())
        if d.is_dir() and d.name not in (*config.MODEL_NAMES, "comparison", "dataset_analysis")
        and any(d.glob("seed_*/test_metrics.json"))
    ]
    for model in (*config.MODEL_NAMES, *extra_models):
        df = collect(model)
        label = LABELS.get(model, f"{model} - Paddy (ours)")
        rows.append({"Source": "OURS (measured)", "Model / dataset": label, "Runs": len(df),
                     **{c.capitalize(): fmt(df, c) for c in cols}})
        if not df.empty:
            plot_rows[label] = {c.capitalize(): df[c].mean() for c in cols}

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison_table.csv", index=False)
    note = ("\n\nPaper rows are numbers REPORTED by Sharma et al. (2022) on different datasets (rice 4 classes / potato 3 classes) "
            "plus the recomputed metrics from Figure 10's confusion matrix. Our rows are measured on the Paddy Disease test split (macro-averaged P/R/F1). "
            "Values are percent; 'mean ± std' appears when several seeds were run.\n")
    (OUT / "comparison_table.md").write_text(table.to_markdown(index=False) + note, encoding="utf-8")
    visualization.plot_model_comparison(pd.DataFrame(plot_rows).T, OUT / "model_comparison.png")

    paper_files = sorted((config.RESULTS_DIR / "paper_cnn").glob("seed_*/test_metrics.json"))
    base_files = sorted((config.RESULTS_DIR / "baseline_cnn").glob("seed_*/test_metrics.json"))
    if paper_files:
        pm = json.loads(paper_files[0].read_text(encoding="utf-8"))
        overall_rows = {
            "Paper Rice\n(Table 3, 4 cls)": {"Accuracy": 99.58, "F1": 99.69},
            "Paper Rice\n(Fig.10, 4 cls)": {"Accuracy": 96.52, "F1": 96.28},
            "Paper Potato\n(Table 4, 3 cls)": {"Accuracy": 97.66, "F1": 98.00},
            "Ours Paper CNN\n(Paddy, 10 cls)": {
                "Accuracy": 100.0 * pm["accuracy"],
                "F1": 100.0 * pm["macro_avg"]["f1"],
            },
        }
        if base_files:
            bm = json.loads(base_files[0].read_text(encoding="utf-8"))
            overall_rows["Ours Baseline\n(Paddy, 10 cls)"] = {
                "Accuracy": 100.0 * bm["accuracy"],
                "F1": 100.0 * bm["macro_avg"]["f1"],
            }
        per_class_f1 = {k: v["f1"] for k, v in pm["per_class"].items()}
        shared = {"bacterial_leaf_blight", "blast", "brown_spot", "tungro"}
        visualization.plot_paper_vs_ours_detailed(
            overall_rows, per_class_f1, shared, 96.28, OUT / "paper_vs_ours_detailed.png",
        )
    print(table.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(f"Missing package: {exc}. Run `pip install -r requirements.txt`.")
