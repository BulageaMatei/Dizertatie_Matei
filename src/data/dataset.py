import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from typing import Optional, Callable, Tuple, List

from config import RAFDB_TO_STANDARD


class FER2013Dataset(Dataset):
    """
    FER2013 dataset loaded from the Kaggle CSV file.

    CSV columns:
        emotion  : integer 0-6  (Angry=0, Disgust=1, Fear=2, Happy=3, Sad=4, Surprise=5, Neutral=6)
        pixels   : space-separated pixel values for a 48x48 grayscale image
        Usage    : Training | PublicTest | PrivateTest

    Download from: https://www.kaggle.com/datasets/msambare/fer2013
    Place at: data/raw/fer2013.csv
    """

    EMOTION_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

    # Common FER folder names -> standard class ids used in this project.
    _NAME_TO_ID = {
        "angry": 0,
        "disgust": 1,
        "fear": 2,
        "happy": 3,
        "sad": 4,
        "surprise": 5,
        "neutral": 6,
    }

    def __init__(
        self,
        data_path: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        indices: Optional[np.ndarray] = None,
    ):
        self.transform = transform
        self.use_csv = False
        self.images = []
        self.labels = np.array([], dtype=np.int64)
        self.pixels = None

        if os.path.isdir(data_path):
            # Folder format: .../fer2013/{train,test}/{emotion_name}/*.jpg
            split_dir = os.path.join(data_path, "train" if split in ("train", "val") else "test")
            samples = []
            if os.path.isdir(split_dir):
                for emotion_dir in os.listdir(split_dir):
                    class_name = emotion_dir.strip().lower()
                    if class_name not in self._NAME_TO_ID:
                        continue
                    class_id = self._NAME_TO_ID[class_name]
                    class_path = os.path.join(split_dir, emotion_dir)
                    if not os.path.isdir(class_path):
                        continue
                    for filename in os.listdir(class_path):
                        img_path = os.path.join(class_path, filename)
                        if os.path.isfile(img_path):
                            samples.append((img_path, class_id))

            if len(samples) == 0:
                raise FileNotFoundError(
                    f"No FER2013 images found in '{split_dir}'. "
                    "Expected subfolders named angry/disgust/fear/happy/sad/surprise/neutral."
                )

            if indices is not None:
                samples = [samples[i] for i in indices]
            self.images = [s[0] for s in samples]
            self.labels = np.array([s[1] for s in samples], dtype=np.int64)
        else:
            # CSV format: fer2013.csv from Kaggle
            self.use_csv = True
            df = pd.read_csv(data_path)

            if split in ("train", "val"):
                df = df[df["Usage"] == "Training"].reset_index(drop=True)
            elif split == "test":
                df = pd.concat([
                    df[df["Usage"] == "PublicTest"],
                    df[df["Usage"] == "PrivateTest"],
                ]).reset_index(drop=True)

            if indices is not None:
                df = df.iloc[indices].reset_index(drop=True)

            self.labels = df["emotion"].values.astype(np.int64)
            self.pixels = df["pixels"].values

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.use_csv:
            pixel_values = np.array(self.pixels[idx].split(" "), dtype=np.uint8).reshape(48, 48)
            image = Image.fromarray(pixel_values, mode="L").convert("RGB")
        else:
            image = Image.open(self.images[idx]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, int(self.labels[idx])

    @property
    def num_classes(self) -> int:
        return 7


class FERPlusDataset(Dataset):
    """
    FER+ dataset in folder format.

    Expected directory layout:
        data_root/
            train/
                angry/ ...jpg
                contempt/ ...jpg
                disgust/ ...jpg
                fear/ ...jpg
                happy/ ...jpg
                neutral/ ...jpg
                sad/ ...jpg
                surprise/ ...jpg   (also accepts 'suprise' typo)
            validation/            (or val/)
                ...
            test/
                ...
    """

    EMOTION_NAMES = [
        "Angry",
        "Contempt",
        "Disgust",
        "Fear",
        "Happy",
        "Neutral",
        "Sad",
        "Surprise",
    ]

    _NAME_TO_ID = {
        "angry": 0,
        "contempt": 1,
        "disgust": 2,
        "fear": 3,
        "happy": 4,
        "neutral": 5,
        "sad": 6,
        "surprise": 7,
        "suprise": 7,  # common folder typo in some FER+ dumps
    }

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        indices: Optional[np.ndarray] = None,
    ):
        self.transform = transform

        split_map = {
            "train": "train",
            "val": "validation",
            "validation": "validation",
            "test": "test",
        }
        target_split = split_map.get(split, split)
        split_dir = os.path.join(data_root, target_split)

        # If "validation" is requested but not present, try "val"
        if target_split == "validation" and not os.path.isdir(split_dir):
            split_dir = os.path.join(data_root, "val")

        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"FER+ split directory not found: '{split_dir}'. "
                "Expected train/validation/test (or val)."
            )

        samples = []
        for emotion_dir in os.listdir(split_dir):
            class_name = emotion_dir.strip().lower()
            if class_name not in self._NAME_TO_ID:
                continue
            class_id = self._NAME_TO_ID[class_name]
            class_path = os.path.join(split_dir, emotion_dir)
            if not os.path.isdir(class_path):
                continue
            for filename in os.listdir(class_path):
                img_path = os.path.join(class_path, filename)
                if os.path.isfile(img_path):
                    samples.append((img_path, class_id))

        if len(samples) == 0:
            raise FileNotFoundError(
                f"No FER+ images found in '{split_dir}'. "
                "Expected class subfolders with jpg/png images."
            )

        if indices is not None:
            samples = [samples[i] for i in indices]

        self.images = [s[0] for s in samples]
        self.labels = np.array([s[1] for s in samples], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.images[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(self.labels[idx])

    @property
    def num_classes(self) -> int:
        return 8


class RAFDBDataset(Dataset):
    """
    RAF-DB dataset (Real-world Affective Faces Database) — basic emotions subset.

    Expected directory layout:
        data_root/
            EmoLabel/
                list_patition_label.txt   (format: "train_XXXXX.jpg  label")
            Image/
                aligned/
                    train_XXXXX_aligned.jpg
                    test_XXXXX_aligned.jpg

    Labels in the file are 1-indexed:
        1=Surprise, 2=Fear, 3=Disgust, 4=Happiness, 5=Sadness, 6=Anger, 7=Neutral
    They are remapped to the standard 0-indexed FER2013 ordering.

    Download from: http://www.whdeng.cn/raf/model1.html
    """

    EMOTION_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        indices: Optional[np.ndarray] = None,
    ):
        self.transform = transform

        label_file = os.path.join(data_root, "EmoLabel", "list_patition_label.txt")
        image_dir = os.path.join(data_root, "Image", "aligned")

        all_images: List[str] = []
        all_labels: List[int] = []

        prefix = "train" if split in ("train", "val") else "test"

        with open(label_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                filename, label = parts[0], int(parts[1])
                if not filename.startswith(prefix):
                    continue
                img_name = filename.replace(".jpg", "_aligned.jpg")
                img_path = os.path.join(image_dir, img_name)
                if os.path.exists(img_path):
                    all_images.append(img_path)
                    all_labels.append(RAFDB_TO_STANDARD[label])

        if indices is not None:
            self.images = [all_images[i] for i in indices]
            self.labels = [all_labels[i] for i in indices]
        else:
            self.images = all_images
            self.labels = all_labels

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = Image.open(self.images[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(self.labels[idx])

    @property
    def num_classes(self) -> int:
        return 7


class TransformSubset(Dataset):
    """
    Wraps a list of (image_path_or_pil, label) pairs and applies a transform.
    Used to give different transforms to train/val splits of the same base dataset.
    """

    def __init__(
        self,
        samples: List[Tuple],
        transform: Optional[Callable] = None,
        is_path: bool = True,
    ):
        self.samples = samples
        self.transform = transform
        self.is_path = is_path

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_data, label = self.samples[idx]
        if self.is_path:
            image = Image.open(img_data).convert("RGB")
        else:
            image = img_data
        if self.transform:
            image = self.transform(image)
        return image, int(label)
