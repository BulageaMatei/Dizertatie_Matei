from dataclasses import dataclass, field
import os
import torch


EMOTION_LABELS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

# RAF-DB uses 1-indexed labels with different ordering.
# This maps RAF-DB label -> standard 0-indexed label (same as FER2013 ordering).
RAFDB_TO_STANDARD = {
    1: 5,  # Surprise
    2: 2,  # Fear
    3: 1,  # Disgust
    4: 3,  # Happiness -> Happy
    5: 4,  # Sadness -> Sad
    6: 0,  # Anger -> Angry
    7: 6,  # Neutral
}


@dataclass
class DataConfig:
    dataset: str = "fer2013"        # "fer2013", "ferplus", or "rafdb"
    data_root: str = "data/raw"
    image_size: int = 224
    num_workers: int = 4
    augmentation: bool = True
    val_split: float = 0.2          # fraction of training data used for validation


@dataclass
class ModelConfig:
    backbone: str = "resnet50"      # "resnet50", "resnet18", "efficientnet_b0"
    num_classes: int = 7            # 7 for FER2013/RAF-DB, 8 for FER+
    pretrained: bool = True
    dropout: float = 0.4


@dataclass
class TrainingConfig:
    batch_size: int = 64
    num_epochs: int = 50
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 10
    seed: int = 42
    device: str = "auto"            # "auto", "cuda", "cpu"
    use_class_weights: bool = True  # compensate for class imbalance
    # Best checkpoint + early stopping: maximize val acc, or minimize val loss (better when overfitting)
    checkpoint_metric: str = "acc"  # "acc" | "loss"


@dataclass
class CLConfig:
    n_folds: int = 5
    min_examples_per_class: int = 1
    calibration_iterations: int = 25
    # From-scratch issue rules (see confident_learning_scratch.py)
    issue_selection: str = "both"   # "prune" | "mismatch" | "both"
    # K-fold models: use val loss for best checkpoint (recommended; fold acc can improve while loss rises)
    cv_checkpoint_metric: str = "loss"  # "acc" | "loss"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    cl: CLConfig = field(default_factory=CLConfig)
    output_dir: str = "outputs"
    experiment_name: str = "experiment"

    def get_device(self) -> torch.device:
        if self.training.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.training.device)

    def get_output_dir(self) -> str:
        path = os.path.join(self.output_dir, self.experiment_name)
        os.makedirs(path, exist_ok=True)
        return path
