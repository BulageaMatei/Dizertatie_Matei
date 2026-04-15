import torchvision.transforms as T
from config import DataConfig


def get_train_transforms(cfg: DataConfig) -> T.Compose:
    return T.Compose([
        T.Resize((cfg.image_size, cfg.image_size)),
        T.RandomHorizontalFlip(p=0.5), # rotim imaginle pe orizontala aleator cu probabilitatea de 0.5
        T.RandomVerticalFlip(p = 0.5),  # rotim imaginle pe verticala aleator cu probabilitatea de 0.5
        T.RandomAffine(0, shear=10, scale=(0.8,1.2)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(cfg: DataConfig) -> T.Compose:
    return T.Compose([
        T.Resize((cfg.image_size, cfg.image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
