"""
losses.py — Loss Functions and Evaluation Metrics
====================================================
DiceLoss, BCEDiceLoss, dice_coefficient, iou_score, hausdorff_distance.
"""

import torch
import torch.nn as nn
import numpy as np
from scipy import ndimage


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        intersection = (probs_flat * targets_flat).sum()
        return 1.0 - (2.0 * intersection + self.smooth) / (
            probs_flat.sum() + targets_flat.sum() + self.smooth
        )


class BCEDiceLoss(nn.Module):
    """Combined loss: 0.5 × BCE + 0.5 × Dice."""
    def __init__(self, pos_weight=None, smooth=1.0):
        super().__init__()
        pw = torch.tensor([pos_weight]) if pos_weight is not None else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        return 0.5 * self.bce(logits, targets) + 0.5 * self.dice(logits, targets)


def dice_coefficient(logits, targets, threshold=0.5, smooth=1e-6):
    """Compute hard Dice coefficient (metric, not differentiable)."""
    with torch.no_grad():
        preds = (torch.sigmoid(logits) > threshold).float().view(-1)
        targets = targets.view(-1)
        inter = (preds * targets).sum()
        return ((2.0 * inter + smooth) / (preds.sum() + targets.sum() + smooth)).item()


def iou_score(logits, targets, threshold=0.5, smooth=1e-6):
    """Compute Intersection over Union (Jaccard Index)."""
    with torch.no_grad():
        preds = (torch.sigmoid(logits) > threshold).float().view(-1)
        targets = targets.view(-1)
        inter = (preds * targets).sum()
        union = preds.sum() + targets.sum() - inter
        return ((inter + smooth) / (union + smooth)).item()


def hausdorff_distance_95(pred_np, gt_np):
    """
    Compute 95th percentile Hausdorff distance between two binary masks.

    Parameters
    ----------
    pred_np, gt_np : np.ndarray
        Binary 3D masks.

    Returns
    -------
    float
        HD95 value, or 0.0 if both masks are empty.
    """
    pred_b = (pred_np > 0).astype(np.uint8)
    gt_b = (gt_np > 0).astype(np.uint8)

    if pred_b.sum() == 0 and gt_b.sum() == 0:
        return 0.0
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return float("inf")

    # Surface voxels via binary erosion
    pred_border = pred_b ^ ndimage.binary_erosion(pred_b).astype(np.uint8)
    gt_border = gt_b ^ ndimage.binary_erosion(gt_b).astype(np.uint8)

    pred_pts = np.argwhere(pred_border)
    gt_pts = np.argwhere(gt_border)

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return float("inf")

    # Compute distance transforms for efficiency
    dt_pred = ndimage.distance_transform_edt(~pred_border.astype(bool))
    dt_gt = ndimage.distance_transform_edt(~gt_border.astype(bool))

    d_pred_to_gt = dt_gt[pred_border.astype(bool)]
    d_gt_to_pred = dt_pred[gt_border.astype(bool)]

    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return float(np.percentile(all_dists, 95))
