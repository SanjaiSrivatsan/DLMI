"""
train_stage1.py — Stage 1: Liver Segmentation Training
========================================================
Trains U-Net (mode='liver') on full axial slices. Logs train/val loss & Dice,
saves best checkpoint, plots training curves.
"""

import os
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import set_seed
from dataset import LiTSDataset, get_train_val_indices
from model import UNet, model_summary
from losses import BCEDiceLoss, dice_coefficient, iou_score


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    """Run one training epoch and return average loss and dice."""
    model.train()
    running_loss, running_dice, n = 0.0, 0.0, 0
    for images, masks in tqdm(loader, desc="  Train", leave=False):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        scheduler.step()
        bs = images.size(0)
        running_loss += loss.item() * bs
        running_dice += dice_coefficient(logits, masks) * bs
        n += bs
    return running_loss / n, running_dice / n


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Run validation and return average loss, dice, iou."""
    model.eval()
    running_loss, running_dice, running_iou, n = 0.0, 0.0, 0.0, 0
    for images, masks in tqdm(loader, desc="  Val  ", leave=False):
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        bs = images.size(0)
        running_loss += loss.item() * bs
        running_dice += dice_coefficient(logits, masks) * bs
        running_iou += iou_score(logits, masks) * bs
        n += bs
    return running_loss / n, running_dice / n, running_iou / n


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Liver Segmentation")
    parser.add_argument("--csv", default="data/verified_pairs.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--pos_weight", type=float, default=9.0,
                        help="BCE pos_weight for class imbalance")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Split
    train_idx, val_idx = get_train_val_indices(args.csv)
    print(f"Train cases: {len(train_idx)}, Val cases: {len(val_idx)}")

    # Datasets
    train_ds = LiTSDataset(args.csv, mode="liver", augment=True, case_indices=train_idx)
    val_ds = LiTSDataset(args.csv, mode="liver", augment=False, case_indices=val_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Model
    model = UNet(in_channels=1, n_classes=1, depth=4, base_features=32).to(device)
    model_summary(model)

    criterion = BCEDiceLoss(pos_weight=args.pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader), epochs=args.epochs
    )

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": []}
    best_dice = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        t_loss, t_dice = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        v_loss, v_dice, v_iou = validate(model, val_loader, criterion, device)

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["val_dice"].append(v_dice)
        history["val_iou"].append(v_iou)

        print(f"  Train Loss: {t_loss:.4f} | Train Dice: {t_dice:.4f}")
        print(f"  Val   Loss: {v_loss:.4f} | Val   Dice: {v_dice:.4f} | Val IoU: {v_iou:.4f}")

        if v_dice > best_dice:
            best_dice = v_dice
            torch.save(model.state_dict(), "checkpoints/stage1_best.pth")
            print(f"  ✔ Best model saved (Dice={best_dice:.4f})")

    # Plot curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_title("Stage 1 — Loss")
    axes[0].legend()
    axes[1].plot(history["val_dice"], label="Dice")
    axes[1].plot(history["val_iou"], label="IoU")
    axes[1].set_title("Stage 1 — Metrics")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("outputs/stage1_curves.png", dpi=150)
    print(f"\nTraining curves saved to outputs/stage1_curves.png")
    print(f"Best Val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
