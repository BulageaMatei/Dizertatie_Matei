import torch
import torch.nn as nn
import torchvision.models as models


class FERModel(nn.Module):
    """
    Facial Expression Recognition model built on a pretrained ImageNet backbone.

    The final classification layers of the backbone are replaced with a custom head:
        Dropout -> Linear(in_features, 512) -> ReLU -> Dropout -> Linear(512, num_classes)

    Supported backbones: resnet18, resnet50, efficientnet_b0
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes

        if backbone == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.resnet18(weights=weights)
            in_features = base.fc.in_features  # 512
            base.fc = nn.Identity()
            self.feature_extractor = base

        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            base = models.resnet50(weights=weights) # importam resnet50
            in_features = base.fc.in_features  # 2048   
            base.fc = nn.Identity()
            self.feature_extractor = base

        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            in_features = base.classifier[1].in_features  # 1280
            base.classifier = nn.Identity()
            self.feature_extractor = base

        else:
            raise ValueError(f"Unsupported backbone: '{backbone}'. Choose from: resnet18, resnet50, efficientnet_b0")

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace = False),
            nn.Linear(in_features, 128, bias = True),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout, inplace = False),
            nn.Linear(128, num_classes, bias = True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return self.classifier(features)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature embeddings (before the classification head)."""
        return self.feature_extractor(x)
