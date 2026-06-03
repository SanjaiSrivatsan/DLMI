#!/usr/bin/env python3
"""
LiTS CT Volume Explorer
========================
Loads a single CT volume and its label mask, applies HU windowing +
normalisation, overlays liver/tumour masks on 3 representative axial
slices, and prints basic dataset statistics.

Usage
-----
    python explore_sample.py                          # sample index 0
    python explore_sample.py --index 4               # use volume-4 / segmentation-4
    python explore_sample.py --index 4 --save        # save figure to PNG instead of displaying

Dependencies
------------
    nibabel, numpy, matplotlib  (all already in .venv)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import nibabel as nib
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR  = Path(__file__).parent / "data"
VOL_DIR   = DATA_DIR / "volumes"
SEG_DIR   = DATA_DIR / "segmentations"


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────
def load_pair(index: int) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    """
    Load a CT volume and its segmentation mask by dataset index.

    Returns
    -------
    volume   : float32 ndarray, raw Hounsfield Units  (H, W, D)
    mask     : int8 ndarray,   label values 0/1/2      (H, W, D)
    spacing  : tuple of mm spacing (x_mm, y_mm, z_mm)
    """
    vol_path = VOL_DIR / f"volume-{index}.nii"
    seg_path = SEG_DIR / f"segmentation-{index}.nii"

    if not vol_path.exists():
        raise FileNotFoundError(f"Volume not found: {vol_path}")
    if not seg_path.exists():
        raise FileNotFoundError(f"Segmentation not found: {seg_path}")

    vol_nii = nib.load(str(vol_path))
    seg_nii = nib.load(str(seg_path))

    # 2. VOXEL SPACING  (x_mm, y_mm, z_mm)
    spacing: tuple[float, ...] = tuple(float(s) for s in vol_nii.header.get_zooms())

    # Load arrays — keep volume as float32, mask as uint8
    volume = vol_nii.get_fdata(dtype=np.float32)   # HU values
    mask   = seg_nii.get_fdata(dtype=np.float32).astype(np.uint8)

    return volume, mask, spacing


# ─────────────────────────────────────────────────────────────────────────────
# 3 + 4. HU WINDOWING  →  NORMALISE
# ─────────────────────────────────────────────────────────────────────────────
HU_MIN = -100   # soft tissue / liver window lower bound
HU_MAX =  400   # soft tissue / liver window upper bound


def window_and_normalise(volume: np.ndarray,
                          hu_min: float = HU_MIN,
                          hu_max: float = HU_MAX) -> np.ndarray:
    """
    Clip HU values to [hu_min, hu_max] and linearly scale to [0, 1].

    The liver/tumour window [-100, 400] suppresses bone (>400 HU) and
    air artefacts (<-100 HU) so subtle soft-tissue contrast is preserved.
    """
    clipped = np.clip(volume, hu_min, hu_max)
    normalised = (clipped - hu_min) / (hu_max - hu_min)   # → [0, 1]
    return normalised.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 5. VISUALISE
# ─────────────────────────────────────────────────────────────────────────────
# Overlay colours
LIVER_COLOUR  = np.array([0.20, 0.80, 0.40, 0.40])   # green,  α=0.4
TUMOUR_COLOUR = np.array([1.00, 0.25, 0.25, 0.60])   # red,    α=0.6


def _pick_slices(mask: np.ndarray, n: int = 3) -> list[int]:
    """
    Pick n representative axial slice indices that contain liver voxels,
    spread across the liver extent (min → max in z).
    """
    z_indices = np.where(mask.sum(axis=(0, 1)) > 0)[0]
    if len(z_indices) == 0:
        # Fall back to evenly spaced across total depth
        depth = mask.shape[2]
        return list(np.linspace(depth // 4, 3 * depth // 4, n, dtype=int))

    lo, hi = z_indices[0], z_indices[-1]
    return list(np.linspace(lo, hi, n, dtype=int))


def visualise(volume_norm: np.ndarray,
              mask: np.ndarray,
              spacing: tuple[float, ...],
              index: int,
              save_path: Path | None = None) -> None:
    """
    Plot 3 axial slices with liver (green) and tumour (red) overlays.
    """
    slices = _pick_slices(mask)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5),
                             facecolor="#0d1117", constrained_layout=True)

    fig.suptitle(
        f"LiTS  ·  Sample {index}   |   "
        f"Spacing: {spacing[0]:.3f} × {spacing[1]:.3f} × {spacing[2]:.1f} mm   |   "
        f"HU window [{HU_MIN}, {HU_MAX}]",
        color="white", fontsize=12, fontweight="bold",
    )

    for ax, z in zip(axes, slices):
        ct_slice   = volume_norm[:, :, z].T          # transpose → (row=y, col=x)
        liver_mask = (mask[:, :, z] == 1).T
        tumour_mask= (mask[:, :, z] == 2).T

        ax.imshow(ct_slice, cmap="gray", origin="upper", vmin=0, vmax=1)

        # Liver overlay
        liver_rgba = np.zeros((*ct_slice.shape, 4), dtype=np.float32)
        liver_rgba[liver_mask] = LIVER_COLOUR
        ax.imshow(liver_rgba, origin="upper")

        # Tumour overlay
        tumour_rgba = np.zeros((*ct_slice.shape, 4), dtype=np.float32)
        tumour_rgba[tumour_mask] = TUMOUR_COLOUR
        ax.imshow(tumour_rgba, origin="upper")

        ax.set_title(f"Axial slice  z = {z}", color="#adbac7", fontsize=10)
        ax.axis("off")

    # Legend
    legend_patches = [
        mpatches.Patch(facecolor=LIVER_COLOUR[:3],  alpha=LIVER_COLOUR[3],  label="Liver  (label 1)"),
        mpatches.Patch(facecolor=TUMOUR_COLOUR[:3], alpha=TUMOUR_COLOUR[3], label="Tumour (label 2)"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=2,
               framealpha=0.2, labelcolor="white", fontsize=10,
               bbox_to_anchor=(0.5, -0.04))

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  Figure saved → {save_path}")
    else:
        plt.show()

    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 6. STATISTICS
# ─────────────────────────────────────────────────────────────────────────────
def print_stats(volume: np.ndarray, mask: np.ndarray,
                spacing: tuple[float, ...], index: int) -> None:
    """Print shape, spacing, voxel counts and volume in mL."""
    voxel_vol_mm3 = spacing[0] * spacing[1] * spacing[2]  # mm³ per voxel

    liver_voxels  = int((mask == 1).sum())
    tumour_voxels = int((mask == 2).sum())
    liver_ml      = liver_voxels  * voxel_vol_mm3 / 1000   # mm³ → mL
    tumour_ml     = tumour_voxels * voxel_vol_mm3 / 1000

    # Slices containing tumour
    tumour_slices = int(((mask == 2).sum(axis=(0, 1)) > 0).sum())

    # HU stats (raw volume, liver region only)
    liver_hu = volume[mask == 1]

    sep = "─" * 52
    print(f"\n  ╔{sep}╗")
    print(f"  ║  LiTS Sample {index:<36d}║")
    print(f"  ╠{sep}╣")
    print(f"  ║  Volume shape          : {str(volume.shape):<26s}║")
    print(f"  ║  Voxel spacing (mm)    : {str(tuple(round(s,4) for s in spacing)):<26s}║")
    print(f"  ║  Voxel volume          : {voxel_vol_mm3:.4f} mm³{'':<18s}║")
    print(f"  ╠{sep}╣")
    print(f"  ║  Liver voxels          : {liver_voxels:<26,}║")
    print(f"  ║  Liver volume          : {liver_ml:<25.1f} mL║")
    print(f"  ║  Liver HU  mean ± std  : {liver_hu.mean():<10.1f} ± {liver_hu.std():<13.1f}║")
    print(f"  ╠{sep}╣")
    print(f"  ║  Tumour voxels         : {tumour_voxels:<26,}║")
    print(f"  ║  Tumour volume         : {tumour_ml:<25.2f} mL║")
    print(f"  ║  Axial slices w/tumour : {tumour_slices:<26}║")
    print(f"  ╚{sep}╝\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise a LiTS CT volume with liver/tumour overlays."
    )
    parser.add_argument("--index", type=int, default=0,
                        help="Dataset index (0–130). Default: 0")
    parser.add_argument("--hu-min", type=float, default=HU_MIN,
                        help=f"Lower HU clip value (default: {HU_MIN})")
    parser.add_argument("--hu-max", type=float, default=HU_MAX,
                        help=f"Upper HU clip value (default: {HU_MAX})")
    parser.add_argument("--save", action="store_true",
                        help="Save figure to PNG instead of displaying interactively")
    args = parser.parse_args()

    print(f"\n  Loading sample {args.index}…")
    volume, mask, spacing = load_pair(args.index)

    print(f"  Applying HU window [{args.hu_min}, {args.hu_max}] and normalising…")
    volume_norm = window_and_normalise(volume, args.hu_min, args.hu_max)

    print_stats(volume, mask, spacing, args.index)

    save_path = Path(f"lits_sample_{args.index}.png") if args.save else None
    print("  Rendering visualisation…")
    visualise(volume_norm, mask, spacing, args.index, save_path=save_path)


if __name__ == "__main__":
    main()
