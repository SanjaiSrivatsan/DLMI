"""
train_stage2.py — Stage 2: Tumour Segmentation Training
=========================================================
Trains U-Net (mode='tumour') on liver-cropped slices. Logs tumour-positive
slice ratio. Saves best checkpoint and training curves.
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
    """Run one training epoch."""
    model.train()
    running_loss, running_dice, n = 0.0, 0.0, 0
    tumour_pos, tumour_total = 0, 0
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
        # Track tumour-positive slice ratio
        tumour_pos += int((masks.sum(dim=(1, 2, 3)) > 0).sum().item())
        tumour_total += bs
    pos_ratio = tumour_pos / max(tumour_total, 1)
    return running_loss / n, running_dice / n, pos_ratio


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Run validation."""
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
    parser = argparse.ArgumentParser(description="Stage 2: Tumour Segmentation")
    parser.add_argument("--csv", default="data/verified_pairs.csv")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--pos_weight", type=float, default=20.0,
                        help="BCE pos_weight — tumour is very rare")
    parser.add_argument("--target_size", type=int, default=256,
                        help="Resize liver crops to this dimension")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_idx, val_idx = get_train_val_indices(args.csv)
    print(f"Train cases: {len(train_idx)}, Val cases: {len(val_idx)}")

    train_ds = LiTSDataset(args.csv, mode="tumour", augment=True,
                           case_indices=train_idx, target_size=args.target_size)
    val_ds = LiTSDataset(args.csv, mode="tumour", augment=False,
                         case_indices=val_idx, target_size=args.target_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = UNet(in_channels=1, n_classes=1, depth=4, base_features=32).to(device)
    model_summary(model)

    criterion = BCEDiceLoss(pos_weight=args.pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, steps_per_epoch=len(train_loader), epochs=args.epochs
    )

    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": [], "tumour_pos_ratio": []}
    best_dice = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        t_loss, t_dice, pos_ratio = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        v_loss, v_dice, v_iou = validate(model, val_loader, criterion, device)

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["val_dice"].append(v_dice)
        history["val_iou"].append(v_iou)
        history["tumour_pos_ratio"].append(pos_ratio)

        print(f"  Train Loss: {t_loss:.4f} | Dice: {t_dice:.4f} | Tumour+ ratio: {pos_ratio:.2%}")
        print(f"  Val   Loss: {v_loss:.4f} | Dice: {v_dice:.4f} | IoU: {v_iou:.4f}")

        if v_dice > best_dice:
            best_dice = v_dice
            torch.save(model.state_dict(), "checkpoints/stage2_best.pth")
            print(f"  ✔ Best model saved (Dice={best_dice:.4f})")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_title("Stage 2 — Loss")
    axes[0].legend()
    axes[1].plot(history["val_dice"], label="Dice")
    axes[1].plot(history["val_iou"], label="IoU")
    axes[1].set_title("Stage 2 — Metrics")
    axes[1].legend()
    axes[2].plot(history["tumour_pos_ratio"], label="Tumour+ ratio", color="red")
    axes[2].set_title("Tumour-Positive Slice Ratio")
    axes[2].legend()
    plt.tight_layout()
    plt.savefig("outputs/stage2_curves.png", dpi=150)
    print(f"\nTraining curves saved to outputs/stage2_curves.png")
    print(f"Best Val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
