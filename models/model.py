"""
Model definitions for Potato Leaf Disease Detection.

Supports multiple pretrained backbones via transfer learning:
  - EfficientNet-B3  (default, best accuracy/speed tradeoff)
  - ResNet-50
  - MobileNetV3-Large  (lightest, fastest inference)

All backbones load ImageNet weights and replace the classifier head
with a task-specific one for NUM_CLASSES outputs.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    EfficientNet_B3_Weights,
    ResNet50_Weights,
    MobileNet_V3_Large_Weights,
)

from utils.dataset import NUM_CLASSES


# ── Dropout + Linear head ──────────────────────────────────────────────────────
class ClassifierHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(x)


# ── Factory function ───────────────────────────────────────────────────────────
def build_model(backbone: str = "efficientnet_b3", pretrained: bool = True,
                freeze_backbone: bool = False, num_classes: int = NUM_CLASSES):
    """
    Returns (model, in_features) for the chosen backbone.

    Args:
        backbone:         One of 'efficientnet_b3', 'resnet50', 'mobilenet_v3'.
        pretrained:       Load ImageNet weights.
        freeze_backbone:  Freeze backbone weights (fine-tune head only).
        num_classes:      Number of output classes.
    """

    backbone = backbone.lower()

    # ── EfficientNet-B3 ────────────────────────────────────────────────────────
    if backbone == "efficientnet_b3":
        weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        model   = models.efficientnet_b3(weights=weights)
        in_feat = model.classifier[1].in_features
        model.classifier = ClassifierHead(in_feat, num_classes)

    # ── ResNet-50 ──────────────────────────────────────────────────────────────
    elif backbone == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model   = models.resnet50(weights=weights)
        in_feat = model.fc.in_features
        model.fc = ClassifierHead(in_feat, num_classes)

    # ── MobileNetV3-Large ──────────────────────────────────────────────────────
    elif backbone == "mobilenet_v3":
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model   = models.mobilenet_v3_large(weights=weights)
        in_feat = model.classifier[0].in_features
        model.classifier = ClassifierHead(in_feat, num_classes)

    else:
        raise ValueError(f"Unknown backbone: '{backbone}'. "
                         "Choose from: efficientnet_b3, resnet50, mobilenet_v3")

    # Optionally freeze backbone
    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name and "fc" not in name:
                param.requires_grad = False

    return model


def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def load_checkpoint(model: nn.Module, checkpoint_path: str,
                    device: torch.device) -> dict:
    """Load a saved checkpoint into the model."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    val_acc = ckpt.get("val_acc")
    acc_str = f"{val_acc:.4f}" if isinstance(val_acc, (int, float)) else str(val_acc or "?")
    print(f"[Checkpoint] Loaded from '{checkpoint_path}' "
          f"(epoch {ckpt.get('epoch', '?')}, val_acc={acc_str})")
    return ckpt
