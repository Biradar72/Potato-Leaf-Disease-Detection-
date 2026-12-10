"""
Evaluation script — Potato Leaf Disease Detection
==================================================
Usage:
    python evaluate.py --checkpoint models/best_model.pth --data_dir data

Outputs:
  - Confusion matrix (PNG)
  - Per-class precision, recall, F1
  - Overall accuracy
"""

import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score
)
from tqdm import tqdm

from models.model import build_model, load_checkpoint
from utils.dataset import (
    get_dataloaders, CLASS_NAMES, DISPLAY_NAMES, NUM_CLASSES
)


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")

    # Load model (auto-detect saved backbone if present)
    ckpt_meta = torch.load(args.checkpoint, map_location=device, weights_only=False)
    backbone = ckpt_meta.get("backbone", args.backbone) if isinstance(ckpt_meta, dict) else args.backbone
    model = build_model(backbone=backbone, pretrained=False).to(device)
    ckpt  = load_checkpoint(model, args.checkpoint, device)
    model.eval()

    # Load val set
    num_workers = 0 if os.name == "nt" else 4
    _, val_loader, _, val_ds = get_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size, num_workers=num_workers
    )

    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            logits = model(images)
            preds  = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="weighted")
    display_names = [DISPLAY_NAMES[c] for c in CLASS_NAMES]

    print("\n" + "="*55)
    print(f"  Overall Accuracy : {acc*100:.2f}%")
    print(f"  Weighted F1      : {f1:.4f}")
    print("="*55)
    print(classification_report(
        all_labels, all_preds, target_names=display_names, digits=4
    ))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="YlOrBr",
        xticklabels=display_names, yticklabels=display_names,
        linewidths=0.5, ax=ax, cbar=True,
    )
    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.set_ylabel("True Label",      fontsize=12, labelpad=10)
    ax.set_title("Confusion Matrix — Potato Disease Detection", fontsize=13, pad=14)
    plt.tight_layout()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\n[Saved] Confusion matrix → {out_path}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="models/best_model.pth")
    parser.add_argument("--data_dir",   type=str, default="data")
    parser.add_argument("--backbone",   type=str, default="mobilenet_v3")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output",     type=str, default="models/confusion_matrix.png")
    parser.add_argument("--no_show",    action="store_true")
    args = parser.parse_args()
    evaluate(args)
