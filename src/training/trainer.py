import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple

from config import Config


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """
    Compute inverse-frequency class weights to handle class imbalance.
    Weights are normalized so they sum to num_classes.
    """
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.FloatTensor(weights)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    save_path: Optional[str] = None,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, List[float]]:
    """
    Full training loop with early stopping and mixed precision (fixed LR, no scheduler).

    Checkpointing and patience use ``cfg.training.checkpoint_metric``:
    ``acc`` = maximize validation accuracy; ``loss`` = minimize validation loss.

    Returns a history dict with train/val loss and accuracy per epoch.
    """
    device = cfg.get_device()
    model = model.to(device)

    criterion = (
        nn.CrossEntropyLoss(weight=class_weights.to(device))
        if class_weights is not None
        else nn.CrossEntropyLoss()
    )

    optimizer = Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    metric = getattr(cfg.training, "checkpoint_metric", "acc")
    if metric not in ("acc", "loss"):
        metric = "acc"

    history: Dict[str, List[float]] = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []
    }
    best_val_acc = 0.0
    best_val_loss = float("inf")
    patience_counter = 0
    eps = 1e-8

    for epoch in range(1, cfg.training.num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        val_loss, val_acc = evaluate_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"  Epoch {epoch:3d}/{cfg.training.num_epochs} | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}"
        )

        if metric == "loss":
            improved = val_loss < best_val_loss - eps
            if improved:
                best_val_loss = val_loss
                patience_counter = 0
                if save_path:
                    torch.save(model.state_dict(), save_path)
                    print(f"    -> Best model saved (val_loss={best_val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= cfg.training.early_stopping_patience:
                    print(
                        f"  Early stopping at epoch {epoch} "
                        f"(no val_loss improvement for {patience_counter} epochs)"
                    )
                    break
        else:
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                if save_path:
                    torch.save(model.state_dict(), save_path)
                    print(f"    -> Best model saved (val_acc={best_val_acc:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= cfg.training.early_stopping_patience:
                    print(
                        f"  Early stopping at epoch {epoch} "
                        f"(no val_acc improvement for {patience_counter} epochs)"
                    )
                    break

    if save_path and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))

    return history
