"""
Confident Learning experiment.

Steps:
  1. K-fold cross-validation to get out-of-sample predicted probabilities.
  2. From-scratch Confident Learning (thresholds, confident joint, Q̂) to flag issues.
  3. Remove detected label issues from the training set.
  4. Retrain the model on the cleaned dataset.
  5. Evaluate and compare against the baseline.
"""

import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.data.dataset import FER2013Dataset, FERPlusDataset, RAFDBDataset
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.fer_model import FERModel
from src.training.trainer import train_model, compute_class_weights
from src.training.evaluate import get_predictions, compute_metrics, print_evaluation
from src.cl.pipeline import (
    get_crossval_predicted_proba,
    find_noisy_labels,
    clean_dataset_indices,
)
from src.utils.visualization import (
    plot_confusion_matrix,
    plot_training_curves,
    plot_noise_analysis,
    compare_metrics,
    plot_per_class_f1_comparison,
)


def run_confident_learning(cfg: Config) -> dict:
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    device = cfg.get_device()
    out = cfg.get_output_dir()
    print(f"\n[CL] device={device}  output={out}")

    val_tf = get_val_transforms(cfg.data)
    train_tf = get_train_transforms(cfg.data)

    # ------------------------------------------------------------------ #
    # Step 1 — Load the full training set (no augmentation for CV)        #
    # ------------------------------------------------------------------ #
    if cfg.data.dataset == "fer2013":
        csv = os.path.join(cfg.data.data_root, "fer2013.csv")
        folder = os.path.join(cfg.data.data_root, "fer2013")
        fer_source = csv if os.path.isfile(csv) else folder
        cv_dataset = FER2013Dataset(fer_source, split="train", transform=val_tf)
        test_ds = FER2013Dataset(fer_source, split="test", transform=val_tf)
        all_train_labels = cv_dataset.labels
        class_names = FER2013Dataset.EMOTION_NAMES

    elif cfg.data.dataset == "ferplus":
        ferplus_root = os.path.join(cfg.data.data_root, "ferplus")
        cv_dataset = FERPlusDataset(ferplus_root, split="train", transform=val_tf)
        test_ds = FERPlusDataset(ferplus_root, split="test", transform=val_tf)
        all_train_labels = np.array(cv_dataset.labels)
        class_names = FERPlusDataset.EMOTION_NAMES

    elif cfg.data.dataset == "rafdb":
        cv_dataset = RAFDBDataset(cfg.data.data_root, split="train", transform=val_tf)
        test_ds = RAFDBDataset(cfg.data.data_root, split="test", transform=val_tf)
        all_train_labels = np.array(cv_dataset.labels)
        class_names = RAFDBDataset.EMOTION_NAMES

    else:
        raise ValueError(f"Unknown dataset: '{cfg.data.dataset}'")

    print(f"[CL] Full train set: {len(cv_dataset)}  Test: {len(test_ds)}")

    # ------------------------------------------------------------------ #
    # Step 2 — Cross-validation probabilities (cached if already done)    #
    # ------------------------------------------------------------------ #
    proba_cache = os.path.join(out, "crossval_proba.npy")
    if os.path.exists(proba_cache):
        print(f"[CL] Loading cached CV probabilities from {proba_cache}")
        predicted_proba = np.load(proba_cache)
    else:
        print("\n[CL] === Step 1: Cross-Validation ===")
        cv_class_weights = (
            compute_class_weights(all_train_labels, cfg.model.num_classes)
            if cfg.training.use_class_weights
            else None
        )

        def model_factory() -> FERModel:
            return FERModel(
                backbone=cfg.model.backbone,
                num_classes=cfg.model.num_classes,
                pretrained=cfg.model.pretrained,
                dropout=cfg.model.dropout,
            )

        predicted_proba = get_crossval_predicted_proba(
            cv_dataset, cfg, model_factory, cv_class_weights
        )
        np.save(proba_cache, predicted_proba)
        print(f"[CL] CV probabilities saved to {proba_cache}")

    # ------------------------------------------------------------------ #
    # Step 3 — Detect label issues                                        #
    # ------------------------------------------------------------------ #
    print("\n[CL] === Step 2: Label Issue Detection ===")
    noise_mask = find_noisy_labels(all_train_labels, predicted_proba, cfg, save_dir=out)
    np.save(os.path.join(out, "noise_mask.npy"), noise_mask)

    plot_noise_analysis(
        all_train_labels,
        noise_mask,
        title=f"Estimated Noise Rate per Class — {cfg.data.dataset.upper()}",
        save_path=os.path.join(out, "noise_analysis.png"),
        class_names=class_names,
    )

    # ------------------------------------------------------------------ #
    # Step 4 — Build cleaned training set                                 #
    # ------------------------------------------------------------------ #
    print("\n[CL] === Step 3: Dataset Cleaning ===")
    all_indices = np.arange(len(cv_dataset))
    clean_idx = clean_dataset_indices(all_indices, noise_mask)
    clean_labels = all_train_labels[clean_idx]

    train_idx, val_idx = train_test_split(
        np.arange(len(clean_idx)),
        test_size=cfg.data.val_split,
        stratify=clean_labels,
        random_state=cfg.training.seed,
    )

    nw = cfg.data.num_workers

    if cfg.data.dataset == "fer2013":
        train_ds = FER2013Dataset(fer_source, split="train", transform=train_tf, indices=clean_idx[train_idx])
        val_ds = FER2013Dataset(fer_source, split="train", transform=val_tf, indices=clean_idx[val_idx])
    elif cfg.data.dataset == "ferplus":
        full_aug = FERPlusDataset(ferplus_root, split="train", transform=train_tf)
        train_ds = Subset(full_aug, clean_idx[train_idx])

        validation_dir = os.path.join(ferplus_root, "validation")
        val_dir_alt = os.path.join(ferplus_root, "val")
        if os.path.isdir(validation_dir) or os.path.isdir(val_dir_alt):
            val_ds = FERPlusDataset(ferplus_root, split="validation", transform=val_tf)
        else:
            full_noaug = FERPlusDataset(ferplus_root, split="train", transform=val_tf)
            val_ds = Subset(full_noaug, clean_idx[val_idx])
    else:
        full_aug = RAFDBDataset(cfg.data.data_root, split="train", transform=train_tf)
        full_noaug = RAFDBDataset(cfg.data.data_root, split="train", transform=val_tf)
        train_ds = Subset(full_aug, clean_idx[train_idx])
        val_ds = Subset(full_noaug, clean_idx[val_idx])

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size,
                              shuffle=True, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size * 2,
                            shuffle=False, num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size * 2,
                             shuffle=False, num_workers=nw, pin_memory=True)

    # ------------------------------------------------------------------ #
    # Step 5 — Retrain on clean data                                      #
    # ------------------------------------------------------------------ #
    print("\n[CL] === Step 4: Training on Cleaned Dataset ===")
    print(f"[CL] clean train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    clean_class_weights = None
    if cfg.training.use_class_weights:
        clean_class_weights = compute_class_weights(clean_labels[train_idx], cfg.model.num_classes)
        print(f"[CL] Class weights: {clean_class_weights.numpy().round(3)}")

    model = FERModel(
        backbone=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        dropout=cfg.model.dropout,
    )

    save_path = os.path.join(out, "best_model.pth")
    history = train_model(model, train_loader, val_loader, cfg, save_path, clean_class_weights)

    plot_training_curves(
        history,
        title="Confident Learning — Training Curves",
        save_path=os.path.join(out, "training_curves.png"),
    )

    # ------------------------------------------------------------------ #
    # Step 6 — Evaluate                                                   #
    # ------------------------------------------------------------------ #
    print("\n[CL] === Step 5: Evaluation ===")
    true_labels, pred_labels, _ = get_predictions(model, test_loader, device)
    print_evaluation(true_labels, pred_labels, cfg.model.num_classes, class_names=class_names)

    plot_confusion_matrix(
        true_labels, pred_labels,
        title="Confident Learning — Confusion Matrix",
        save_path=os.path.join(out, "confusion_matrix.png"),
        class_names=class_names,
    )

    metrics = compute_metrics(true_labels, pred_labels, cfg.model.num_classes, class_names=class_names)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # ------------------------------------------------------------------ #
    # Compare with baseline if results exist                              #
    # ------------------------------------------------------------------ #
    dataset_tag = cfg.data.dataset
    baseline_metrics_path = os.path.join(
        cfg.output_dir, f"baseline_{dataset_tag}", "metrics.json"
    )
    if os.path.exists(baseline_metrics_path):
        with open(baseline_metrics_path) as f:
            baseline_metrics = json.load(f)

        compare_metrics(
            baseline_metrics,
            metrics,
            title=f"Baseline vs Confident Learning — {dataset_tag.upper()}",
            save_path=os.path.join(out, "comparison_overall.png"),
        )
        plot_per_class_f1_comparison(
            baseline_metrics,
            metrics,
            title=f"Per-Class F1: Baseline vs CL — {dataset_tag.upper()}",
            save_path=os.path.join(out, "comparison_per_class_f1.png"),
            class_names=class_names,
        )

    print(f"[CL] Results saved to {out}")
    return metrics


if __name__ == "__main__":
    cfg = Config()
    cfg.data.dataset = "fer2013"
    cfg.data.data_root = "data/raw"
    cfg.model.backbone = "resnet50"
    cfg.training.num_epochs = 50
    cfg.experiment_name = "cl_fer2013"
    run_confident_learning(cfg)
