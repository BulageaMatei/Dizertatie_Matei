"""
Confident Learning pipeline.

Steps:
  1. K-fold cross-validation to collect out-of-sample predicted probabilities
     for every training sample.
  2. From-scratch CL: per-class thresholds, confident joint, calibration,
     joint estimate, label-issue detection (see confident_learning_scratch.py).
  3. Return a boolean mask of likely mislabeled examples for retraining.

Reference:
    Northcutt, C., Jiang, L., & Chuang, I. (2021).
    Confident learning: Estimating uncertainty in dataset labels.
    Journal of Artificial Intelligence Research, 70, 1373-1411.
"""

import copy
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from typing import Callable, Optional

from config import Config, EMOTION_LABELS
from src.cl.confident_learning_scratch import (
    find_label_issues_scratch,
    save_cl_artifacts,
)


@torch.no_grad()
def _predict_proba(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> np.ndarray:
    """Collect softmax probabilities for all samples in *loader*."""
    model.eval()
    all_probs = []
    for images, _ in tqdm(loader, desc="    Predict", leave=False):
        images = images.to(device, non_blocking=True)
        probs = torch.softmax(model(images), dim=1).cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


def get_crossval_predicted_proba(
    dataset,
    cfg: Config,
    model_factory: Callable[[], nn.Module],
    class_weights: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """
    Train K models via stratified K-fold cross-validation and collect
    out-of-sample predicted probabilities for every training sample.

    Each sample appears exactly once in a held-out fold, so the returned
    array has shape (N, num_classes) with no data leakage.

    Args:
        dataset       : PyTorch Dataset (full training split, no augmentation)
        cfg           : experiment configuration
        model_factory : callable that returns a freshly initialised FERModel
        class_weights : optional tensor for weighted cross-entropy

    Returns:
        predicted_proba of shape (N, num_classes)
    """
    from src.training.trainer import train_model

    labels = np.array([dataset[i][1] for i in range(len(dataset))])
    n = len(dataset)
    num_classes = cfg.model.num_classes
    device = cfg.get_device()

    predicted_proba = np.zeros((n, num_classes), dtype=np.float32)

    skf = StratifiedKFold(
        n_splits=cfg.cl.n_folds,
        shuffle=True,
        random_state=cfg.training.seed,
    )

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(n), labels)):
        print(f"\n  [CL] Fold {fold + 1}/{cfg.cl.n_folds}  "
              f"(train={len(train_idx)}, val={len(val_idx)})")

        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_subset,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=cfg.training.batch_size * 2,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            pin_memory=device.type == "cuda",
        )

        fold_cfg = copy.deepcopy(cfg)
        # Use fewer epochs per fold to keep total CV time reasonable
        fold_cfg.training.num_epochs = max(15, cfg.training.num_epochs // 3)
        fold_cfg.training.early_stopping_patience = 5
        # Prefer val loss for fold checkpoints (avoids saving late, overfit epochs)
        cv_metric = getattr(cfg.cl, "cv_checkpoint_metric", "loss")
        fold_cfg.training.checkpoint_metric = cv_metric if cv_metric in ("acc", "loss") else "loss"

        model = model_factory().to(device)
        train_model(model, train_loader, val_loader, fold_cfg, class_weights=class_weights)

        proba = _predict_proba(model, val_loader, device, num_classes)
        predicted_proba[val_idx] = proba

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return predicted_proba


def find_noisy_labels(
    labels: np.ndarray,
    predicted_proba: np.ndarray,
    cfg: Config,
    save_dir: Optional[str] = None,
) -> np.ndarray:
    """
    Confident Learning from scratch: thresholds → confident joint → calibration
    → Q̂ → label issues. Optionally persists matrices under ``save_dir``.
    """
    print("\n[CL] Detecting label issues (from-scratch Confident Learning) ...")

    issue_indices, artifacts = find_label_issues_scratch(
        predicted_proba,
        labels,
        min_examples_per_class=cfg.cl.min_examples_per_class,
        calibration_iterations=cfg.cl.calibration_iterations,
        selection=cfg.cl.issue_selection,
    )

    noise_mask = np.zeros(len(labels), dtype=bool)
    noise_mask[issue_indices] = True

    K = cfg.model.num_classes
    class_names = [EMOTION_LABELS.get(i, str(i)) for i in range(K)]
    print("  Per-class confidence thresholds τ_j (argmax=j, top-m average):")
    for j in range(K):
        print(f"    class {j} ({class_names[j]:10s}): τ = {artifacts.thresholds[j]:.4f}")

    print("\n  Confident joint C_raw (rows=given label, cols=predicted):")
    print(np.array2string(artifacts.confident_joint_raw.astype(int), max_line_width=100))

    print("\n  Calibrated confident joint C_cal:")
    print(np.array2string(np.round(artifacts.confident_joint_calibrated, 1), max_line_width=100))

    print("\n  Estimated joint Q̂ (normalized C_cal):")
    print(np.array2string(np.round(artifacts.joint_distribution, 4), max_line_width=100))

    print("\n  Estimated noise rates ρ̂_i per given class:")
    for i in range(K):
        print(f"    class {i} ({class_names[i]:10s}): ρ̂ = {artifacts.noise_rates[i]:.4f}")

    if save_dir:
        prefix = os.path.join(save_dir, "cl_scratch")
        save_cl_artifacts(prefix, artifacts)
        print(f"\n  Saved CL matrices → {prefix}_*.npy and {prefix}_summary.json")

    total = len(labels)
    noisy = int(noise_mask.sum())
    print(f"\n[CL] Flagged {noisy}/{total} label issues ({noisy / total:.2%})")

    print("\n  Per-class issue counts:")
    for cls_id in range(K):
        cls_name = class_names[cls_id]
        cls_mask = labels == cls_id
        n_issues = int((noise_mask & cls_mask).sum())
        n_total = int(cls_mask.sum())
        rate = n_issues / max(n_total, 1)
        print(f"    {cls_name:10s} : {n_issues:4d} / {n_total:4d}  ({rate:.2%})")

    return noise_mask


def clean_dataset_indices(
    all_indices: np.ndarray,
    noise_mask: np.ndarray,
) -> np.ndarray:
    """Return the subset of *all_indices* not flagged as noisy."""
    clean_indices = all_indices[~noise_mask]
    removed = noise_mask.sum()
    print(f"\n[CL] Clean dataset: {len(clean_indices)} samples  (removed {removed})")
    return clean_indices
