"""
Baseline FER experiment.

Trains a CNN on the chosen dataset without any label cleaning and evaluates
on the test set. Results are saved to outputs/<experiment_name>/.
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
from src.utils.visualization import (
    plot_confusion_matrix,
    plot_training_curves,
    plot_class_distribution,
)


def _build_splits(cfg: Config):
    """Load dataset and return (train_ds, val_ds, test_ds, train_labels, class_names)."""
    train_tf = get_train_transforms(cfg.data)
    val_tf = get_val_transforms(cfg.data)

    if cfg.data.dataset == "fer2013":
        csv = os.path.join(cfg.data.data_root, "fer2013.csv")
        folder = os.path.join(cfg.data.data_root, "fer2013")
        fer_source = csv if os.path.isfile(csv) else folder

        full_train = FER2013Dataset(fer_source, split="train", transform=None)
        test_ds = FER2013Dataset(fer_source, split="test", transform=val_tf)
        class_names = FER2013Dataset.EMOTION_NAMES

        all_labels = full_train.labels
        train_idx, val_idx = train_test_split(
            np.arange(len(full_train)),
            test_size=cfg.data.val_split,
            stratify=all_labels,
            random_state=cfg.training.seed,
        )

        train_ds = FER2013Dataset(fer_source, split="train", transform=train_tf, indices=train_idx)
        val_ds = FER2013Dataset(fer_source, split="train", transform=val_tf, indices=val_idx)
        train_labels = all_labels[train_idx]

    elif cfg.data.dataset == "ferplus":
        ferplus_root = os.path.join(cfg.data.data_root, "ferplus")
        full_train_aug = FERPlusDataset(ferplus_root, split="train", transform=train_tf)
        full_train_noaug = FERPlusDataset(ferplus_root, split="train", transform=val_tf)
        test_ds = FERPlusDataset(ferplus_root, split="test", transform=val_tf)
        class_names = FERPlusDataset.EMOTION_NAMES

        # Prefer official validation split if available; otherwise split train.
        validation_dir = os.path.join(ferplus_root, "validation")
        val_dir_alt = os.path.join(ferplus_root, "val")
        if os.path.isdir(validation_dir) or os.path.isdir(val_dir_alt):
            val_ds = FERPlusDataset(ferplus_root, split="validation", transform=val_tf)
            train_ds = full_train_aug
            train_labels = np.array(full_train_aug.labels)
        else:
            all_labels = np.array(full_train_aug.labels)
            train_idx, val_idx = train_test_split(
                np.arange(len(full_train_aug)),
                test_size=cfg.data.val_split,
                stratify=all_labels,
                random_state=cfg.training.seed,
            )
            train_ds = Subset(full_train_aug, train_idx)
            val_ds = Subset(full_train_noaug, val_idx)
            train_labels = all_labels[train_idx]

    elif cfg.data.dataset == "rafdb":
        # For RAF-DB, load twice so each split has its own transform
        full_train_aug = RAFDBDataset(cfg.data.data_root, split="train", transform=train_tf)
        full_train_noaug = RAFDBDataset(cfg.data.data_root, split="train", transform=val_tf)
        test_ds = RAFDBDataset(cfg.data.data_root, split="test", transform=val_tf)

        all_labels = np.array(full_train_aug.labels)
        train_idx, val_idx = train_test_split(
            np.arange(len(full_train_aug)),
            test_size=cfg.data.val_split,
            stratify=all_labels,
            random_state=cfg.training.seed,
        )

        train_ds = Subset(full_train_aug, train_idx)
        val_ds = Subset(full_train_noaug, val_idx)
        train_labels = all_labels[train_idx]
        class_names = RAFDBDataset.EMOTION_NAMES

    else:
        raise ValueError(f"Unknown dataset: '{cfg.data.dataset}'")

    return train_ds, val_ds, test_ds, train_labels, class_names


def run_baseline(cfg: Config) -> dict:
    torch.manual_seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)

    device = cfg.get_device()
    out = cfg.get_output_dir()
    print(f"\n[Baseline] device={device}  output={out}")

    train_ds, val_ds, test_ds, train_labels, class_names = _build_splits(cfg)
    print(f"[Baseline] train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    plot_class_distribution(
        train_labels,
        title=f"Train Class Distribution — {cfg.data.dataset.upper()}",
        save_path=os.path.join(out, "class_distribution.png"),
        class_names=class_names,
    )

    nw = cfg.data.num_workers
    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size,
                              shuffle=True, num_workers=nw, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size * 2,
                            shuffle=False, num_workers=nw, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.training.batch_size * 2,
                             shuffle=False, num_workers=nw, pin_memory=True)

    class_weights = None
    if cfg.training.use_class_weights:
        class_weights = compute_class_weights(train_labels, cfg.model.num_classes)
        print(f"[Baseline] Class weights: {class_weights.numpy().round(3)}")

    model = FERModel(
        backbone=cfg.model.backbone,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        dropout=cfg.model.dropout,
    )

    save_path = os.path.join(out, "best_model.pth")
    print("\n[Baseline] Training ...")
    history = train_model(model, train_loader, val_loader, cfg, save_path, class_weights)

    plot_training_curves(
        history,
        title="Baseline — Training Curves",
        save_path=os.path.join(out, "training_curves.png"),
    )

    print("\n[Baseline] Evaluating on test set ...")
    true_labels, pred_labels, _ = get_predictions(model, test_loader, device)
    print_evaluation(true_labels, pred_labels, cfg.model.num_classes, class_names=class_names)

    plot_confusion_matrix(
        true_labels, pred_labels,
        title="Baseline — Confusion Matrix",
        save_path=os.path.join(out, "confusion_matrix.png"),
        class_names=class_names,
    )

    metrics = compute_metrics(true_labels, pred_labels, cfg.model.num_classes, class_names=class_names)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Baseline] Results saved to {out}")
    return metrics


if __name__ == "__main__":
    cfg = Config()
    cfg.data.dataset = "fer2013"
    cfg.data.data_root = "data/raw"
    cfg.model.backbone = "resnet50"
    cfg.training.num_epochs = 50
    cfg.experiment_name = "baseline_fer2013"
    run_baseline(cfg)
