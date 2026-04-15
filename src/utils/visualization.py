import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import confusion_matrix
from typing import Dict, List, Optional

from config import EMOTION_LABELS

_CLASS_NAMES = [EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))]


def _resolve_class_names(
    labels: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> List[str]:
    if class_names is not None:
        return class_names
    if labels is not None:
        n = int(np.max(labels)) + 1 if len(labels) > 0 else len(_CLASS_NAMES)
        return [EMOTION_LABELS.get(i, str(i)) for i in range(n)]
    return _CLASS_NAMES


def _save_or_show(save_path: Optional[str]) -> None:
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close()


def plot_confusion_matrix(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    normalize: bool = True,
    class_names: Optional[List[str]] = None,
) -> None:
    names = _resolve_class_names(true_labels, class_names)
    num_classes = len(names)
    cm = confusion_matrix(true_labels, pred_labels, labels=list(range(num_classes)))

    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
        fmt = ".2f"
    else:
        fmt = "d"

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        linewidths=0.5,
        vmin=0,
        vmax=1 if normalize else None,
    )
    plt.title(title, fontsize=14, fontweight="bold")
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    _save_or_show(save_path)


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str = "Training Curves",
    save_path: Optional[str] = None,
) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], label="Train", color="royalblue")
    ax1.plot(epochs, history["val_loss"], label="Validation", color="tomato")
    ax1.set_title("Loss", fontsize=13)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train", color="royalblue")
    ax2.plot(epochs, history["val_acc"], label="Validation", color="tomato")
    ax2.set_title("Accuracy", fontsize=13)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    plt.tight_layout()
    _save_or_show(save_path)


def plot_class_distribution(
    labels: np.ndarray,
    title: str = "Class Distribution",
    save_path: Optional[str] = None,
    class_names: Optional[List[str]] = None,
) -> None:
    names = _resolve_class_names(labels, class_names)
    counts = np.bincount(labels, minlength=len(names))
    palette = sns.color_palette("Set2", len(names))

    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, counts, color=palette)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Emotion")
    plt.ylabel("Count")

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    _save_or_show(save_path)


def plot_noise_analysis(
    labels: np.ndarray,
    noise_mask: np.ndarray,
    title: str = "Estimated Noise Rate per Class",
    save_path: Optional[str] = None,
    class_names: Optional[List[str]] = None,
) -> None:
    names = _resolve_class_names(labels, class_names)
    noise_rates = []
    for i in range(len(names)):
        cls_mask = labels == i
        rate = (noise_mask & cls_mask).sum() / max(cls_mask.sum(), 1)
        noise_rates.append(rate)

    palette = sns.color_palette("Set1", len(names))
    plt.figure(figsize=(10, 5))
    bars = plt.bar(names, noise_rates, color=palette)
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Emotion")
    plt.ylabel("Estimated Noise Rate")
    plt.gca().yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))

    for bar, rate in zip(bars, noise_rates):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{rate:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    _save_or_show(save_path)


def compare_metrics(
    baseline_metrics: Dict[str, float],
    cl_metrics: Dict[str, float],
    title: str = "Baseline vs Confident Learning",
    save_path: Optional[str] = None,
) -> None:
    keys = ["accuracy", "macro_f1", "weighted_f1"]
    display_labels = ["Accuracy", "Macro F1", "Weighted F1"]

    x = np.arange(len(keys))
    width = 0.35

    baseline_vals = [baseline_metrics.get(k, 0.0) for k in keys]
    cl_vals = [cl_metrics.get(k, 0.0) for k in keys]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, baseline_vals, width, label="Baseline", color="steelblue", alpha=0.85)
    bars2 = ax.bar(x + width / 2, cl_vals, width, label="Confident Learning", color="darkorange", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(display_labels, fontsize=12)
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar in bars2:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    _save_or_show(save_path)


def plot_per_class_f1_comparison(
    baseline_metrics: Dict[str, float],
    cl_metrics: Dict[str, float],
    title: str = "Per-Class F1: Baseline vs Confident Learning",
    save_path: Optional[str] = None,
    class_names: Optional[List[str]] = None,
) -> None:
    names = _resolve_class_names(class_names=class_names)
    f1_baseline = [baseline_metrics.get(f"f1_{n}", 0.0) for n in names]
    f1_cl = [cl_metrics.get(f"f1_{n}", 0.0) for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width / 2, f1_baseline, width, label="Baseline", color="steelblue", alpha=0.85)
    ax.bar(x + width / 2, f1_cl, width, label="Confident Learning", color="darkorange", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("F1-Score")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save_or_show(save_path)
