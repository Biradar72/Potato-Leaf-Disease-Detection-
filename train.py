
"""
Potato Leaf Disease Detection - Training Script
================================================

Classes:
    0 - Potato___Early_blight
    1 - Potato___Late_blight
    2 - Potato___healthy

Usage:
    python train.py --epochs 10
    python train.py --epochs 30 --backbone mobilenet_v3

For CPU training on Windows, recommended:
    python train.py --epochs 10 --backbone mobilenet_v3 --batch_size 16 --num_workers 0
"""

# ============================================================
# IMPORTANT:
# Import PyTorch FIRST.
# This helps avoid DLL initialization issues on Windows.
# ============================================================

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from models.model import build_model, count_parameters, load_checkpoint
from utils.dataset import get_dataloaders, CLASS_NAMES, NUM_CLASSES


# ============================================================
# Device
# ============================================================

def get_device():

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] CUDA: {torch.cuda.get_device_name(0)}")

    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Apple MPS")

    else:
        device = torch.device("cpu")
        print("[Device] CPU")
        print("[Warning] CPU training will be slower than GPU training.")

    return device


# ============================================================
# Save checkpoint
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    val_acc,
    val_loss,
    path,
    backbone="mobilenet_v3"
):

    torch.save(
        {
            "epoch": epoch,
            "backbone": backbone,
            "model_state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_acc": float(val_acc),
            "val_loss": float(val_loss),
            "class_names": CLASS_NAMES,
        },
        path,
    )

    print(f"  [Checkpoint] Saved -> {path}")


# ============================================================
# Calculate class weights
# ============================================================

def calculate_class_weights(dataset):

    """
    Calculates class weights to reduce the effect of
    class imbalance.

    Your current dataset is approximately:

        Early Blight : 800
        Late Blight  : 800
        Healthy      : 121

    Therefore Healthy receives a higher weight.
    """

    labels = []

    for _, label in dataset.samples:
        labels.append(label)

    labels = np.array(labels)

    class_counts = np.bincount(
        labels,
        minlength=NUM_CLASSES
    )

    print("\n[Class Distribution]")

    for i, count in enumerate(class_counts):
        class_name = (
            CLASS_NAMES[i]
            if i < len(CLASS_NAMES)
            else str(i)
        )

        print(
            f"  {class_name}: {count} images"
        )

    total = len(labels)

    weights = total / (
        NUM_CLASSES * class_counts
    )

    weights = torch.tensor(
        weights,
        dtype=torch.float32
    )

    print("\n[Class Weights]")

    for i, weight in enumerate(weights):
        print(
            f"  {CLASS_NAMES[i]}: "
            f"{weight.item():.4f}"
        )

    return weights


# ============================================================
# One training / validation epoch
# ============================================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    phase
):

    is_train = phase == "train"

    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress = tqdm(
        loader,
        desc=f"{phase:>5}",
        leave=False,
        ncols=100
    )

    for images, labels in progress:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        if is_train:
            optimizer.zero_grad(
                set_to_none=True
            )

        # AMP only on CUDA
        use_amp = device.type == "cuda"

        with torch.set_grad_enabled(is_train):

            with autocast(
                device_type=device.type,
                enabled=use_amp
            ):

                logits = model(images)

                loss = criterion(
                    logits,
                    labels
                )

            if is_train:

                if use_amp:

                    scaler.scale(
                        loss
                    ).backward()

                    scaler.unscale_(
                        optimizer
                    )

                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0
                    )

                    scaler.step(
                        optimizer
                    )

                    scaler.update()

                else:

                    # Normal CPU training
                    loss.backward()

                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0
                    )

                    optimizer.step()

        predictions = logits.argmax(
            dim=1
        )

        total_loss += (
            loss.item() * images.size(0)
        )

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += images.size(0)

        current_acc = (
            total_correct / total_samples
        )

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{current_acc * 100:.1f}%"
        )

    average_loss = (
        total_loss / total_samples
    )

    average_accuracy = (
        total_correct / total_samples
    )

    return average_loss, average_accuracy


# ============================================================
# Main training function
# ============================================================

def train(args):

    print("=" * 70)
    print("POTATO LEAF DISEASE DETECTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    # --------------------------------------------------------
    # Create models directory
    # --------------------------------------------------------

    os.makedirs(
        "models",
        exist_ok=True
    )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    print("\n[Data] Loading dataset...")

    train_loader, val_loader, train_ds, val_ds = (
        get_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    )

    print(
        f"  Training images   : {len(train_ds):,}"
    )

    print(
        f"  Validation images : {len(val_ds):,}"
    )

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    class_weights = calculate_class_weights(
        train_ds
    )

    class_weights = class_weights.to(
        device
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        f"\n[Model] Building {args.backbone}..."
    )

    model = build_model(
        backbone=args.backbone,
        pretrained=True,
        freeze_backbone=args.freeze_backbone,
    )

    model = model.to(device)

    parameters = count_parameters(
        model
    )

    print(
        f"  Total parameters     : "
        f"{parameters['total']:,}"
    )

    print(
        f"  Trainable parameters : "
        f"{parameters['trainable']:,}"
    )

    print(
        f"  Frozen parameters    : "
        f"{parameters['frozen']:,}"
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.1
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=args.lr,
        weight_decay=1e-4,
    )

    # --------------------------------------------------------
    # Scheduler
    # --------------------------------------------------------

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )

    # --------------------------------------------------------
    # AMP scaler
    # --------------------------------------------------------

    scaler = GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    # --------------------------------------------------------
    # Resume checkpoint
    # --------------------------------------------------------

    start_epoch = 1

    if (
        args.resume
        and Path(args.resume).exists()
    ):

        print(
            f"\n[Resume] Loading checkpoint: "
            f"{args.resume}"
        )

        checkpoint = load_checkpoint(
            model,
            args.resume,
            device
        )

        start_epoch = (
            checkpoint.get(
                "epoch",
                0
            ) + 1
        )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    best_val_accuracy = 0.0
    patience_count = 0

    history = []

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print(
        f"Epochs       : {args.epochs}"
    )

    print(
        f"Batch size   : {args.batch_size}"
    )

    print(
        f"Learning rate: {args.lr}"
    )

    print(
        f"Backbone     : {args.backbone}"
    )

    print(
        f"Workers      : {args.num_workers}"
    )

    print("=" * 70)

    # ========================================================
    # Training loop
    # ========================================================

    for epoch in range(
        start_epoch,
        args.epochs + 1
    ):

        start_time = time.time()

        print(
            f"\nEpoch {epoch}/{args.epochs}"
        )

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        train_loss, train_accuracy = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            phase="train",
        )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        val_loss, val_accuracy = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            phase="val",
        )

        # ----------------------------------------------------
        # Scheduler
        # ----------------------------------------------------

        scheduler.step()

        current_lr = (
            scheduler.get_last_lr()[0]
        )

        elapsed = (
            time.time() - start_time
        )

        # ----------------------------------------------------
        # Results
        # ----------------------------------------------------

        print(
            f"\n  Train Loss : "
            f"{train_loss:.4f}"
        )

        print(
            f"  Train Acc  : "
            f"{train_accuracy * 100:.2f}%"
        )

        print(
            f"  Val Loss   : "
            f"{val_loss:.4f}"
        )

        print(
            f"  Val Acc    : "
            f"{val_accuracy * 100:.2f}%"
        )

        print(
            f"  Learning Rate : "
            f"{current_lr:.2e}"
        )

        print(
            f"  Time       : "
            f"{elapsed:.1f}s"
        )

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_accuracy,
                "val_loss": val_loss,
                "val_acc": val_accuracy,
            }
        )

        # ----------------------------------------------------
        # Best model
        # ----------------------------------------------------

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = (
                val_accuracy
            )

            patience_count = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_acc=val_accuracy,
                val_loss=val_loss,
                path="models/best_model.pth",
                backbone=args.backbone,
            )

        else:

            patience_count += 1

            print(
                f"  No improvement "
                f"({patience_count}/{args.patience})"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if patience_count >= args.patience:

            print(
                f"\n[Early Stopping] "
                f"No improvement for "
                f"{args.patience} epochs."
            )

            break

    # ========================================================
    # Save final model
    # ========================================================

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        val_acc=val_accuracy,
        val_loss=val_loss,
        path="models/last_model.pth",
        backbone=args.backbone,
    )

    # ========================================================
    # Save history
    # ========================================================

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        "models/training_history.csv",
        index=False
    )

    # ========================================================
    # Finished
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "[DONE] Training completed."
    )

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        "Best model:"
        " models/best_model.pth"
    )

    print(
        "Last model:"
        " models/last_model.pth"
    )

    print(
        "Training history:"
        " models/training_history.csv"
    )

    print("=" * 70)


# ============================================================
# Command-line arguments
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Train Potato Leaf Disease "
            "Classification Model"
        )
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Dataset directory"
    )

    parser.add_argument(
        "--backbone",
        type=str,
        default="mobilenet_v3",
        choices=[
            "efficientnet_b3",
            "resnet50",
            "mobilenet_v3",
        ],
        help="Model backbone"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs"
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Training batch size"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="Learning rate"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help=(
            "DataLoader workers. "
            "Use 0 on Windows for stability."
        )
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=7,
        help="Early stopping patience"
    )

    parser.add_argument(
        "--freeze_backbone",
        action="store_true",
        help=(
            "Freeze backbone and train "
            "only the classifier"
        )
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint path"
    )

    args = parser.parse_args()

    train(args)