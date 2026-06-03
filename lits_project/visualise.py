"""
visualise.py — Report Card Visualisation
==========================================
Generates a clinical-style PNG report card with axial slices,
ground truth vs prediction overlays, 3D surface rendering,
and a footer with clinical metrics.
"""

import os
import argparse
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure
import warnings

from tumour_burden import compute_volumes
from evaluate import dice_3d


def apply_overlay(image, liver_mask, tumour_mask, alpha=0.4):
    """Overlay masks on a grayscale image."""
    img_rgb = np.stack([image, image, image], axis=-1)
    
    # Liver overlay (Green)
    liver_rgb = np.zeros_like(img_rgb)
    liver_rgb[:, :, 1] = 1.0
    
    # Tumour overlay (Red)
    tumour_rgb = np.zeros_like(img_rgb)
    tumour_rgb[:, :, 0] = 1.0
    
    # Create mask boolean arrays
    l_mask = (liver_mask > 0) & (tumour_mask == 0)
    t_mask = (tumour_mask > 0)
    
    img_rgb[l_mask] = img_rgb[l_mask] * (1 - alpha) + liver_rgb[l_mask] * alpha
    img_rgb[t_mask] = img_rgb[t_mask] * (1 - alpha) + tumour_rgb[t_mask] * alpha
    
    return img_rgb


def render_3d(ax, liver_mask, tumour_mask, downsample=2):
    """Render 3D surface of liver and tumour using marching cubes."""
    # Downsample to save memory and speed up rendering
    l_mask = liver_mask[::downsample, ::downsample, ::downsample]
    t_mask = tumour_mask[::downsample, ::downsample, ::downsample]
    
    # Render Liver
    if np.any(l_mask):
        try:
            verts, faces, _, _ = measure.marching_cubes(l_mask, 0.5)
            mesh = Poly3DCollection(verts[faces], alpha=0.3, facecolor='green')
            ax.add_collection3d(mesh)
        except Exception as e:
            print(f"Warning: Liver 3D render failed: {e}")
            
    # Render Tumour
    if np.any(t_mask):
        try:
            verts, faces, _, _ = measure.marching_cubes(t_mask, 0.5)
            mesh = Poly3DCollection(verts[faces], alpha=0.8, facecolor='red')
            ax.add_collection3d(mesh)
        except Exception as e:
            print(f"Warning: Tumour 3D render failed: {e}")
            
    ax.set_xlim(0, l_mask.shape[0])
    ax.set_ylim(0, l_mask.shape[1])
    ax.set_zlim(0, l_mask.shape[2])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    
    # Set a nice viewing angle
    ax.view_init(elev=30, azim=45)
    ax.set_box_aspect((1, 1, 1))


def generate_report_card(case_idx, vol_path, gt_seg_path, pred_liver_path, pred_tumour_path, out_dir="outputs"):
    """Generate the clinical report card for a single case."""
    os.makedirs(out_dir, exist_ok=True)
    
    # Load data
    vol_img = nib.load(vol_path)
    vol_data = vol_img.get_fdata(dtype=np.float32)
    header = vol_img.header
    
    # HU Windowing for display
    hu_min, hu_max = -100, 400
    vol_data = np.clip(vol_data, hu_min, hu_max)
    vol_data = (vol_data - hu_min) / (hu_max - hu_min)
    
    # GT Data
    gt_data = nib.load(gt_seg_path).get_fdata(dtype=np.uint8)
    gt_liver = (gt_data > 0).astype(np.uint8)
    gt_tumour = (gt_data == 2).astype(np.uint8)
    
    # Predicted Data
    if os.path.exists(pred_liver_path) and os.path.exists(pred_tumour_path):
        pred_liver = nib.load(pred_liver_path).get_fdata(dtype=np.uint8)
        pred_tumour = nib.load(pred_tumour_path).get_fdata(dtype=np.uint8)
    else:
        print(f"Warning: Missing predictions for case {case_idx}. Generating GT-only report.")
        pred_liver = np.zeros_like(gt_liver)
        pred_tumour = np.zeros_like(gt_tumour)
        
    # Calculate metrics
    gt_stats = compute_volumes(gt_liver, gt_tumour, header)
    pred_stats = compute_volumes(pred_liver, pred_tumour, header)
    
    l_dice = dice_3d(pred_liver, gt_liver)
    t_dice = dice_3d(pred_tumour, gt_tumour)
    
    # Find 3 slices containing the liver/tumour to display
    liver_coords = np.where(gt_liver > 0)
    if len(liver_coords[2]) > 0:
        z_min, z_max = np.min(liver_coords[2]), np.max(liver_coords[2])
        # Find slices with tumours if possible
        tumour_coords = np.where(gt_tumour > 0)
        if len(tumour_coords[2]) > 0:
            tz_min, tz_max = np.min(tumour_coords[2]), np.max(tumour_coords[2])
            slices = [tz_min, (tz_min + tz_max)//2, tz_max]
        else:
            slices = [z_min + (z_max-z_min)//4, z_min + (z_max-z_min)//2, z_min + 3*(z_max-z_min)//4]
    else:
        slices = [vol_data.shape[2]//4, vol_data.shape[2]//2, 3*vol_data.shape[2]//4]
        
    # Create the Plot
    fig = plt.figure(figsize=(15, 20))
    fig.suptitle(f"LiTS Clinical Report Card — Case {case_idx}", fontsize=24, fontweight='bold', y=0.98)
    
    # Row 1: Original CT
    for i, z in enumerate(slices):
        ax = fig.add_subplot(5, 3, i + 1)
        ax.imshow(np.rot90(vol_data[:, :, z]), cmap='gray')
        ax.set_title(f"Original CT (Slice {z})")
        ax.axis('off')
        
    # Row 2: Ground Truth
    for i, z in enumerate(slices):
        ax = fig.add_subplot(5, 3, i + 4)
        overlay = apply_overlay(vol_data[:, :, z], gt_liver[:, :, z], gt_tumour[:, :, z])
        ax.imshow(np.rot90(overlay))
        ax.set_title("Ground Truth")
        ax.axis('off')
        
    # Row 3: Predictions
    for i, z in enumerate(slices):
        ax = fig.add_subplot(5, 3, i + 7)
        overlay = apply_overlay(vol_data[:, :, z], pred_liver[:, :, z], pred_tumour[:, :, z])
        ax.imshow(np.rot90(overlay))
        ax.set_title("Prediction")
        ax.axis('off')
        
    # Row 4: 3D Render
    ax3d = fig.add_subplot(5, 1, 4, projection='3d')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        render_3d(ax3d, pred_liver, pred_tumour)
    ax3d.set_title("3D Surface Rendering (Green=Liver, Red=Tumour)", pad=20)
    
    # Row 5: Text Metrics Box
    ax_text = fig.add_subplot(5, 1, 5)
    ax_text.axis('off')
    
    metrics_text = (
        f"CLINICAL METRICS SUMMARY\n\n"
        f"Ground Truth:\n"
        f"  Liver Volume: {gt_stats['liver_volume_ml']:.1f} cm³ | Tumour Volume: {gt_stats['tumour_volume_ml']:.2f} cm³\n"
        f"  Tumour Burden: {gt_stats['tumour_burden_pct']:.2f}% | Lesion Count: {gt_stats['num_tumour_lesions']}\n\n"
        f"Prediction:\n"
        f"  Liver Volume: {pred_stats['liver_volume_ml']:.1f} cm³ | Tumour Volume: {pred_stats['tumour_volume_ml']:.2f} cm³\n"
        f"  Tumour Burden: {pred_stats['tumour_burden_pct']:.2f}% | Lesion Count: {pred_stats['num_tumour_lesions']}\n\n"
        f"Performance:\n"
        f"  Liver Dice: {l_dice:.4f} | Tumour Dice: {t_dice:.4f} | Burden Error: {abs(gt_stats['tumour_burden_pct'] - pred_stats['tumour_burden_pct']):.2f}%\n"
    )
    
    ax_text.text(0.5, 0.5, metrics_text, fontsize=16, ha='center', va='center', 
                 bbox=dict(facecolor='whitesmoke', alpha=0.8, boxstyle='round,pad=1'))
                 
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(out_dir, f"report_case_{case_idx}.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Generated report card: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate clinical report card")
    parser.add_argument("--case_idx", type=str, required=True)
    parser.add_argument("--vol", required=True)
    parser.add_argument("--gt", required=True)
    parser.add_argument("--pred_liver", required=True)
    parser.add_argument("--pred_tumour", required=True)
    parser.add_argument("--outdir", default="outputs")
    args = parser.parse_args()
    
    generate_report_card(args.case_idx, args.vol, args.gt, args.pred_liver, args.pred_tumour, args.outdir)
