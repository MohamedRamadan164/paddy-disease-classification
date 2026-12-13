import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


def _save(fig, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", out_path)
    return out_path


def plot_class_distribution(counts: pd.Series, out_path: Path, title: str = "Class distribution") -> Path:
    counts = counts.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=counts.values, y=counts.index, ax=ax, color="#4c8c4a")
    for i, v in enumerate(counts.values):
        ax.text(v + counts.max() * 0.01, i, str(int(v)), va="center", fontsize=9)
    ax.set_xlabel("Number of images")
    ax.set_ylabel("")
    ax.set_title(title)
    return _save(fig, out_path)


def plot_split_distribution(split_counts: pd.DataFrame, out_path: Path) -> Path:
    """split_counts: rows = classes, columns = splits."""
    fig, ax = plt.subplots(figsize=(10, 5))
    split_counts.plot(kind="bar", ax=ax)
    ax.set_ylabel("Number of images")
    ax.set_xlabel("")
    ax.set_title("Images per class in each split")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    return _save(fig, out_path)


def plot_training_curves(history: pd.DataFrame, out_path: Path, title: str = "Training history") -> Path:
    """Accuracy and loss, training vs validation, side by side."""
    epochs = np.arange(1, len(history) + 1)
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, label in ((ax_acc, "accuracy", "Accuracy"), (ax_loss, "loss", "Loss")):
        ax.plot(epochs, history[key], label=f"Train {label.lower()}")
        ax.plot(epochs, history[f"val_{key}"], label=f"Validation {label.lower()}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"Model {label.lower()}")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    return _save(fig, out_path)


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], out_path: Path, normalize: bool = False,
                          title: str = "Confusion matrix") -> Path:
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=".2f" if normalize else ".0f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax, cbar=True)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title + (" (row-normalised)" if normalize else ""))
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    return _save(fig, out_path)


def plot_model_comparison(table: pd.DataFrame, out_path: Path, title: str = "Model comparison (test set)") -> Path:
    """table: index = model label, columns = metric names (values in percent)."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    table.plot(kind="bar", ax=ax, width=0.72)
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 112)
    ax.set_title(title, pad=28)
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=12, ha="right")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=len(table.columns), frameon=False)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=7.5, padding=2, rotation=90)
    return _save(fig, out_path)


def plot_paper_vs_ours_detailed(
    overall_rows: Dict[str, Dict[str, float]],
    per_class_f1: Dict[str, float],
    shared_classes: set,
    paper_ref_f1: float,
    out_path: Path,
) -> Path:
    """Two-panel comparison: overall accuracy/F1 vs paper and per-class F1 on Paddy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    labels = list(overall_rows.keys())
    accs = [overall_rows[k]["Accuracy"] for k in labels]
    f1s = [overall_rows[k]["F1"] for k in labels]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, accs, w, label="Accuracy (%)", color="#2b6cb0")
    b2 = ax1.bar(x + w / 2, f1s, w, label="F1-Score (%)", color="#dd6b20")
    ax1.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    ax1.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percent (%)")
    ax1.set_title("Overall: Paper vs. Our Re-implementation")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    sorted_cls = sorted(per_class_f1.items(), key=lambda kv: kv[1])
    cls_names = [k for k, _ in sorted_cls]
    cls_vals = [100.0 * v for _, v in sorted_cls]
    colors = ["#2f855a" if c in shared_classes else "#718096" for c in cls_names]
    bars = ax2.barh(cls_names, cls_vals, color=colors)
    ax2.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax2.axvline(paper_ref_f1, color="#c53030", linestyle="--", linewidth=1.2,
                label=f"Paper Fig.10 Macro-F1 ({paper_ref_f1:.1f}%)")
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Test F1-Score (%)")
    ax2.set_title("Our Paper CNN Per-Class F1 (Green = 4 Rice Diseases in Paper)")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle("Detailed Comparison: Sharma et al. (2022) vs. Our Paddy CNN", fontsize=12, fontweight="bold")
    return _save(fig, out_path)


def plot_sample_grid(images: np.ndarray, labels: np.ndarray, class_names: List[str], out_path: Path,
                     per_class: int = 3, seed: int = 0) -> Path:
    """A grid with `per_class` random examples of each class (images: uint8 N,H,W,3)."""
    rng = np.random.default_rng(seed)
    n_classes = len(class_names)
    fig, axes = plt.subplots(n_classes, per_class, figsize=(per_class * 2, n_classes * 2), squeeze=False)
    for c, name in enumerate(class_names):
        idx = np.flatnonzero(labels == c)
        chosen = rng.choice(idx, size=min(per_class, len(idx)), replace=False) if len(idx) else []
        for j in range(per_class):
            ax = axes[c][j]
            ax.axis("off")
            if j < len(chosen):
                ax.imshow(images[chosen[j]])
            if j == 0:
                ax.set_title(name, fontsize=8, loc="left")
    return _save(fig, out_path)


def plot_top_probabilities(probs: Dict[str, float], out_path: Optional[Path] = None):
    """Horizontal bar chart of class probabilities; returns the figure if no path is given."""
    items = sorted(probs.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([k for k, _ in items], [v for _, v in items], color="#4c8c4a")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability")
    if out_path is None:
        fig.tight_layout()
        return fig
    return _save(fig, out_path)
