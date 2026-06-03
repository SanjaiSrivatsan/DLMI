"""
tumour_burden.py — Volume and Tumour Burden Calculation
=========================================================
Computes liver volume, tumour volume, tumour burden %, lesion count,
and largest lesion volume from 3D segmentation masks.
"""

import os
import csv
import numpy as np
import nibabel as nib
from scipy import ndimage


def compute_volumes(liver_mask, tumour_mask, nifti_header):
    """
    Compute clinical volumetric metrics from binary masks.

    Parameters
    ----------
    liver_mask : np.ndarray
        Binary 3D mask (liver region including tumour).
    tumour_mask : np.ndarray
        Binary 3D mask (tumour only).
    nifti_header : nib.Nifti1Header
        NIfTI header for voxel spacing.

    Returns
    -------
    dict with keys:
        liver_volume_ml, tumour_volume_ml, tumour_burden_pct,
        num_tumour_lesions, largest_lesion_ml
    """
    zooms = nifti_header.get_zooms()
    dx, dy, dz = float(zooms[0]), float(zooms[1]), float(zooms[2])
    voxel_vol_mm3 = dx * dy * dz
    voxel_vol_cm3 = voxel_vol_mm3 / 1000.0

    liver_voxels = int(np.sum(liver_mask > 0))
    tumour_voxels = int(np.sum(tumour_mask > 0))

    liver_vol = liver_voxels * voxel_vol_cm3
    tumour_vol = tumour_voxels * voxel_vol_cm3

    burden = (tumour_vol / liver_vol * 100.0) if liver_vol > 0 else 0.0

    # Connected components for lesion counting
    if tumour_voxels > 0:
        labelled, num_lesions = ndimage.label(tumour_mask > 0)
        lesion_sizes = ndimage.sum(tumour_mask > 0, labelled, range(1, num_lesions + 1))
        largest_lesion_ml = float(np.max(lesion_sizes)) * voxel_vol_cm3
    else:
        num_lesions = 0
        largest_lesion_ml = 0.0

    return {
        "liver_volume_ml": liver_vol,
        "tumour_volume_ml": tumour_vol,
        "tumour_burden_pct": burden,
        "num_tumour_lesions": num_lesions,
        "largest_lesion_ml": largest_lesion_ml,
    }


def batch_burden_report(predictions_folder, ground_truth_folder, output_csv="outputs/burden_report.csv"):
    """
    Run compute_volumes on all matched cases and save a CSV report.

    Expects:
        predictions_folder/case_X/pred_liver.nii.gz
        predictions_folder/case_X/pred_tumour.nii.gz
        ground_truth_folder/segmentation-X.nii (or .nii.gz)
        ground_truth_folder/../volumes/volume-X.nii (for header)
    """
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    rows = []

    case_dirs = sorted([d for d in os.listdir(predictions_folder)
                        if os.path.isdir(os.path.join(predictions_folder, d))])

    for case_name in case_dirs:
        case_idx = case_name.replace("case_", "")
        pred_dir = os.path.join(predictions_folder, case_name)

        pred_liver_path = os.path.join(pred_dir, "pred_liver.nii.gz")
        pred_tumour_path = os.path.join(pred_dir, "pred_tumour.nii.gz")

        if not os.path.exists(pred_liver_path):
            continue

        # Load predictions
        pred_liver = nib.load(pred_liver_path).get_fdata().astype(np.uint8)
        pred_tumour = nib.load(pred_tumour_path).get_fdata().astype(np.uint8)

        # Load ground truth
        gt_path = None
        for ext in [".nii", ".nii.gz"]:
            p = os.path.join(ground_truth_folder, f"segmentation-{case_idx}{ext}")
            if os.path.exists(p):
                gt_path = p
                break
        if gt_path is None:
            continue

        gt_data = nib.load(gt_path).get_fdata().astype(np.uint8)
        gt_liver = (gt_data > 0).astype(np.uint8)
        gt_tumour = (gt_data == 2).astype(np.uint8)

        # Get header from volume for spacing
        vol_path = None
        vol_dir = os.path.join(os.path.dirname(ground_truth_folder), "volumes")
        for ext in [".nii", ".nii.gz"]:
            p = os.path.join(vol_dir, f"volume-{case_idx}{ext}")
            if os.path.exists(p):
                vol_path = p
                break
        header = nib.load(vol_path).header if vol_path else nib.load(gt_path).header

        gt_stats = compute_volumes(gt_liver, gt_tumour, header)
        pred_stats = compute_volumes(pred_liver, pred_tumour, header)

        rows.append({
            "case_id": case_idx,
            "gt_liver_ml": f"{gt_stats['liver_volume_ml']:.1f}",
            "pred_liver_ml": f"{pred_stats['liver_volume_ml']:.1f}",
            "gt_tumour_ml": f"{gt_stats['tumour_volume_ml']:.2f}",
            "pred_tumour_ml": f"{pred_stats['tumour_volume_ml']:.2f}",
            "gt_burden_pct": f"{gt_stats['tumour_burden_pct']:.2f}",
            "pred_burden_pct": f"{pred_stats['tumour_burden_pct']:.2f}",
            "burden_error_pct": f"{abs(gt_stats['tumour_burden_pct'] - pred_stats['tumour_burden_pct']):.2f}",
            "num_lesions": pred_stats["num_tumour_lesions"],
            "largest_lesion_ml": f"{pred_stats['largest_lesion_ml']:.2f}",
        })

    if rows:
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Burden report saved to {output_csv}")

        # Compute aggregate stats
        errors = [abs(float(r["gt_burden_pct"]) - float(r["pred_burden_pct"])) for r in rows]
        print(f"  Mean Absolute Error: {np.mean(errors):.2f}%")
        gt_b = [float(r["gt_burden_pct"]) for r in rows]
        pred_b = [float(r["pred_burden_pct"]) for r in rows]
        if len(gt_b) > 1:
            corr = np.corrcoef(gt_b, pred_b)[0, 1]
            print(f"  Pearson R: {corr:.4f}")

    return rows
