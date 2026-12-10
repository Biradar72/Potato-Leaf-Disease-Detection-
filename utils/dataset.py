"""
Dataset utilities for Potato Leaf Disease Detection.
Expects data folder structure:
    data/
      train/
        Potato___Early_blight/
        Potato___Late_blight/
        Potato___healthy/
      val/
        Potato___Early_blight/
        Potato___Late_blight/
        Potato___healthy/

Compatible with the PlantVillage dataset (available on Kaggle).
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Class definitions ──────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]

CLASS_LABELS = {name: idx for idx, name in enumerate(CLASS_NAMES)}

DISPLAY_NAMES = {
    "Potato___Early_blight": "Early Blight",
    "Potato___Late_blight":  "Late Blight",
    "Potato___healthy":      "Healthy",
}

NUM_CLASSES = len(CLASS_NAMES)

# ── Image size ─────────────────────────────────────────────────────────────────
IMG_SIZE = 224


# ── Albumentations augmentation pipelines ─────────────────────────────────────
def get_train_transforms():
    return A.Compose([
        A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.7, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=30, p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.GaussNoise(p=0.2),
        A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(8, 16), hole_width_range=(8, 16), p=0.3),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([
        A.Resize(height=IMG_SIZE, width=IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_inference_transforms():
    """For single-image prediction at inference time."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])


# ── Dataset class ──────────────────────────────────────────────────────────────
class PotatoDiseaseDataset(Dataset):
    """
    Loads images from a folder organised by class sub-folders.
    Falls back gracefully if a class folder is missing.
    """

    def __init__(self, root_dir: str, transform=None, split: str = "train"):
        self.root_dir  = Path(root_dir)
        self.transform = transform
        self.split     = split
        self.samples   = []  # list of (path, label_idx)

        allowed_exts = {".jpg", ".jpeg", ".png"}
        for class_name in CLASS_NAMES:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                print(f"[Warning] Missing folder: {class_dir}")
                continue
            for img_path in sorted(class_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in allowed_exts:
                    self.samples.append((img_path, CLASS_LABELS[class_name]))

        print(f"[{split}] Loaded {len(self.samples)} images across {NUM_CLASSES} classes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        return image, label


# ── DataLoader factory ─────────────────────────────────────────────────────────
def get_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 4):
    train_ds = PotatoDiseaseDataset(
        root_dir=os.path.join(data_dir, "train"),
        transform=get_train_transforms(),
        split="train",
    )
    val_ds = PotatoDiseaseDataset(
        root_dir=os.path.join(data_dir, "val"),
        transform=get_val_transforms(),
        split="val",
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    return train_loader, val_loader, train_ds, val_ds
