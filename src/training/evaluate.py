import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from tqdm import tqdm
from typing import Dict, Optional, Tuple

from config import EMOTION_LABELS


@torch.no_grad()
def get_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on a DataLoader.

    Returns:
        true_labels     : shape (N,)
        pred_labels     : shape (N,)  — argmax predictions
        pred_probs      : shape (N, C) — softmax probabilities
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in tqdm(loader, desc="  Eval "):
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)

        all_labels.append(labels.numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def compute_metrics(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    num_classes: int = 7,
    class_names: Optional[list] = None,
) -> Dict[str, float]:
    """Return a flat dict of scalar metrics."""
    acc = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(true_labels, pred_labels, average="weighted", zero_division=0)

    per_class_f1 = f1_score(true_labels, pred_labels, average=None, zero_division=0)
    cm = confusion_matrix(true_labels, pred_labels, labels=list(range(num_classes)), normalize="true")
    per_class_acc = cm.diagonal()

    metrics: Dict[str, float] = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }

    for i in range(num_classes):
        if class_names is not None and i < len(class_names):
            name = class_names[i]
        else:
            name = EMOTION_LABELS.get(i, str(i))
        if i < len(per_class_f1):
            metrics[f"f1_{name}"] = float(per_class_f1[i])
            metrics[f"acc_{name}"] = float(per_class_acc[i])

    return metrics


def print_evaluation(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    num_classes: int = 7,
    class_names: Optional[list] = None,
) -> None:
    if class_names is not None and len(class_names) >= num_classes:
        label_names = class_names[:num_classes]
    else:
        label_names = [EMOTION_LABELS.get(i, str(i)) for i in range(num_classes)]
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(classification_report(true_labels, pred_labels, target_names=label_names, zero_division=0))
    metrics = compute_metrics(true_labels, pred_labels, num_classes, class_names=class_names)
    print(f"Overall Accuracy : {metrics['accuracy']:.4f}")
    print(f"Macro F1-Score   : {metrics['macro_f1']:.4f}")
    print(f"Weighted F1      : {metrics['weighted_f1']:.4f}")
    print("=" * 60 + "\n")
