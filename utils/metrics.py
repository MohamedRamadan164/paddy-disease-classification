from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict:
    """Accuracy, confusion matrix, per-class P/R/F1, macro and weighted averages.

    All averages are computed from the same predictions; zero_division=0 is used so a
    class that is never predicted yields 0 instead of an exception.
    """
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_samples": int(len(y_true)),
        "macro_avg": {"precision": float(macro[0]), "recall": float(macro[1]), "f1": float(macro[2])},
        "weighted_avg": {"precision": float(weighted[0]), "recall": float(weighted[1]), "f1": float(weighted[2])},
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def format_report(metrics: Dict) -> str:
    """Plain-text classification report built from compute_metrics output."""
    width = max(len(n) for n in metrics["per_class"]) + 2
    lines = [f"{'class':<{width}}{'precision':>10}{'recall':>10}{'f1-score':>10}{'support':>10}"]
    for name, m in metrics["per_class"].items():
        lines.append(f"{name:<{width}}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['support']:>10d}")
    lines.append("")
    lines.append(f"{'accuracy':<{width}}{'':>20}{metrics['accuracy']:>10.4f}{metrics['n_samples']:>10d}")
    for key in ("macro_avg", "weighted_avg"):
        m = metrics[key]
        lines.append(f"{key:<{width}}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{metrics['n_samples']:>10d}")
    return "\n".join(lines)
