"""
evaluate.py — Full Evaluation with Metrics Table
===================================================
Runs two-stage inference on all validation cases, computes per-case
and mean metrics, prints formatted table, saves CSV and scatter plot.
"""

import os
import csv
import glob
import random
import argparse
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils import set_seed
from inference import TwoStagePredictor
from tumour_burden import compute_volumes
from losses import hausdorff_distance_95


def dice_3d(pred, gt):
    """Dice between two binary 3D masks."""
    p = (pred > 0).astype(np.float64).ravel()
    g = (gt > 0).astype(np.float64).ravel()
    inter = (p * g).sum()
    total = p.sum() + g.sum()
    return (2.0 * inter / total) if total > 0 else 1.0


def iou_3d(pred, gt):
    """IoU between two binary 3D masks."""
    p = (pred > 0).ravel()
    g = (gt > 0).ravel()
    inter = (p & g).sum()
    union = (p | g).sum()
    return float(inter / union) if union > 0 else 1.0


def main():
    parser = argparse.ArgumentParser(description="Full evaluation on validation set")
    parser.add_argument("--csv", default="data/verified_pairs.csv")
    parser.add_argument("--stage1", default="checkpoints/stage1_best.pth")
    parser.add_argument("--stage2", default="checkpoints/stage2_best.pth")
    args = parser.parse_args()

    set_seed(42)
    os.makedirs("outputs", exist_ok=True)

    # Get val indices (same deterministic split)
    indices = []
    with open(args.csv, "r") as f:
        for row in csv.DictReader(f):
            indices.append(int(row["index"]))
    random.seed(42)
    random.shuffle(indices)
    split = int(len(indices) * 0.8)
    val_indices = indices[split:]

    # Build vol/seg path map
    path_map = {}
    with open(args.csv, "r") as f:
        for row in csv.DictReader(f):
            path_map[int(row["index"])] = row

    predictor = TwoStagePredictor(args.stage1, args.stage2)
    results = []

    for idx in tqdm(val_indices, desc="Evaluating"):
        row = path_map.get(idx)
        if row is None:
            continue

        vol_path = row["volume_path"]
        seg_path = row["seg_path"]

        liver_pred, tumour_pred, nii = predictor.run(vol_path)
        seg_data = nib.load(seg_path).get_fdata(dtype=np.float32).astype(np.uint8)
        liver_gt = (seg_data > 0).astype(np.uint8)
        tumour_gt = (seg_data == 2).astype(np.uint8)

        ld = dice_3d(liver_pred, liver_gt)
        li = iou_3d(liver_pred, liver_gt)
        lh = hausdorff_distance_95(liver_pred, liver_gt)
        td = dice_3d(tumour_pred, tumour_gt)
        ti = iou_3d(tumour_pred, tumour_gt)
        th = hausdorff_distance_95(tumour_pred, tumour_gt)

        gt_stats = compute_volumes(liver_gt, tumour_gt, nii.header)
        pred_stats = compute_volumes(liver_pred, tumour_pred, nii.header)
        burden_err = abs(gt_stats["tumour_burden_pct"] - pred_stats["tumour_burden_pct"])

        results.append({
            "case_id": idx,
            "liver_dice": ld, "liver_iou": li, "liver_hd95": lh,
            "tumour_dice": td, "tumour_iou": ti, "tumour_hd95": th,
            "gt_burden": gt_stats["tumour_burden_pct"],
            "pred_burden": pred_stats["tumour_burden_pct"],
            "burden_error": burden_err,
        })

    # Print table
    header = f"{'Case':<8} | {'L-Dice':<8} | {'L-IoU':<7} | {'L-HD95':<8} | {'T-Dice':<8} | {'T-IoU':<7} | {'T-HD95':<8} | {'GT B%':<7} | {'Pred B%':<8} | {'Err%':<6}"
    sep = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in results:
        print(f"{r['case_id']:<8} | {r['liver_dice']:<8.4f} | {r['liver_iou']:<7.4f} | {r['liver_hd95']:<8.2f} | "
              f"{r['tumour_dice']:<8.4f} | {r['tumour_iou']:<7.4f} | {r['tumour_hd95']:<8.2f} | "
              f"{r['gt_burden']:<7.2f} | {r['pred_burden']:<8.2f} | {r['burden_error']:<6.2f}")

    # Averages
    n = len(results)
    if n > 0:
        avg = lambda k: np.mean([r[k] for r in results])
        print(f"{sep}")
        print(f"{'MEAN':<8} | {avg('liver_dice'):<8.4f} | {avg('liver_iou'):<7.4f} | {avg('liver_hd95'):<8.2f} | "
              f"{avg('tumour_dice'):<8.4f} | {avg('tumour_iou'):<7.4f} | {avg('tumour_hd95'):<8.2f} | "
              f"{'—':<7} | {'—':<8} | {avg('burden_error'):<6.2f}")

        gt_b = [r["gt_burden"] for r in results]
        pred_b = [r["pred_burden"] for r in results]
        if len(gt_b) > 1:
            corr = np.corrcoef(gt_b, pred_b)[0, 1]
            print(f"\nTumour Burden Pearson R: {corr:.4f}")

    # Save CSV
    csv_path = "outputs/evaluation_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to {csv_path}")

    # Scatter plot
    gt_b = [r["gt_burden"] for r in results]
    pred_b = [r["pred_burden"] for r in results]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(gt_b, pred_b, alpha=0.7, edgecolors="k", s=40)
    lim = max(max(gt_b, default=1), max(pred_b, default=1)) * 1.1
    ax.plot([0, lim], [0, lim], "r--", label="Perfect")
    ax.set_xlabel("Ground Truth Tumour Burden (%)")
    ax.set_ylabel("Predicted Tumour Burden (%)")
    ax.set_title("Tumour Burden: Predicted vs Ground Truth")
    if len(gt_b) > 1:
        r2 = np.corrcoef(gt_b, pred_b)[0, 1] ** 2
        ax.annotate(f"R² = {r2:.3f}", xy=(0.05, 0.9), xycoords="axes fraction", fontsize=12)
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/burden_scatter.png", dpi=150)
    print("Scatter plot saved to outputs/burden_scatter.png")


if __name__ == "__main__":
    main()
