"""
utils.py — Shared helpers for the LiTS Segmentation Project
=============================================================
Provides: unzip_lits(), set_seed(), and common ANSI colour helpers.
"""

import os
import sys
import csv
import zipfile
import random
import numpy as np
import nibabel as nib
from pathlib import Path

# ── ANSI colour helpers ──────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def unzip_lits(src_folder: str, dest_folder: str, save_csv: bool = True) -> str:
    """
    Unzip all .nii.zip files from src_folder into dest_folder/volumes/ and
    dest_folder/segmentations/, verify with nibabel, and save verified_pairs.csv.

    Parameters
    ----------
    src_folder : str
        Path containing volume-X.nii.zip and segmentation-X.nii.zip files.
    dest_folder : str
        Root destination path. Will create volumes/ and segmentations/ inside.
    save_csv : bool
        Whether to write verified_pairs.csv.

    Returns
    -------
    str
        Path to the generated CSV file.
    """
    src = Path(src_folder)
    dst = Path(dest_folder)
    vol_dst = dst / "volumes"
    seg_dst = dst / "segmentations"
    vol_dst.mkdir(parents=True, exist_ok=True)
    seg_dst.mkdir(parents=True, exist_ok=True)

    print(f"{BOLD}{CYAN}═══ LiTS Unzip & Verify ═══{RESET}")
    print(f"  Source : {src}")
    print(f"  Target : {dst}\n")

    # ── Phase 1: Unzip ───────────────────────────────────────────────────────
    zip_files = sorted(src.glob("*.nii.zip"))
    if not zip_files:
        print(f"{RED}✘ No .nii.zip files found in {src}{RESET}")
        sys.exit(1)

    extracted_vols, extracted_segs = [], []
    corrupt_zips = []

    for zf_path in zip_files:
        prefix = "volumes" if zf_path.name.startswith("volume-") else "segmentations"
        target_dir = vol_dst if prefix == "volumes" else seg_dst

        try:
            with zipfile.ZipFile(zf_path, "r") as zf:
                nii_names = [n for n in zf.namelist() if n.endswith(".nii")]
                for name in nii_names:
                    out_path = target_dir / name
                    if not out_path.exists():
                        zf.extract(name, target_dir)
                    (extracted_vols if prefix == "volumes" else extracted_segs).append(out_path)
        except zipfile.BadZipFile:
            corrupt_zips.append(zf_path.name)
        except Exception as e:
            corrupt_zips.append(f"{zf_path.name}: {e}")

    print(f"  Extracted {len(extracted_vols)} volumes, {len(extracted_segs)} segmentations")
    if corrupt_zips:
        for c in corrupt_zips:
            print(f"  {RED}✘ Corrupt: {c}{RESET}")

    # ── Phase 2: Verify & Build CSV ──────────────────────────────────────────
    vol_files = {int(p.stem.split("-")[1]): p for p in sorted(vol_dst.glob("volume-*.nii*"))}
    seg_files = {int(p.stem.split("-")[1]): p for p in sorted(seg_dst.glob("segmentation-*.nii*"))}

    all_indices = sorted(set(vol_files.keys()) | set(seg_files.keys()))
    matched, missing, corrupt_nii = [], [], []
    rows = []

    for idx in all_indices:
        v, s = vol_files.get(idx), seg_files.get(idx)
        if v is None or s is None:
            missing.append(idx)
            continue
        try:
            vol_img = nib.load(str(v))
            seg_img = nib.load(str(s))
            shape = vol_img.shape
            zooms = vol_img.header.get_zooms()
            seg_data = seg_img.get_fdata(dtype=np.float32)
            has_tumour = bool(np.any(seg_data == 2))
            matched.append(idx)
            rows.append({
                "index": idx,
                "volume_path": str(v),
                "seg_path": str(s),
                "shape": f"{shape[0]}x{shape[1]}x{shape[2]}",
                "spacing_x": f"{float(zooms[0]):.4f}",
                "spacing_y": f"{float(zooms[1]):.4f}",
                "spacing_z": f"{float(zooms[2]):.4f}",
                "has_tumour": has_tumour,
            })
        except Exception as e:
            corrupt_nii.append(f"index {idx}: {e}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n  {GREEN}✔ Matched pairs : {len(matched)}{RESET}")
    print(f"  Missing pairs  : {len(missing)}")
    print(f"  Corrupt NIfTI  : {len(corrupt_nii)}")
    tumour_count = sum(1 for r in rows if r["has_tumour"])
    print(f"  Cases w/ tumour: {tumour_count} / {len(matched)}")

    # ── Write CSV ────────────────────────────────────────────────────────────
    csv_path = str(dst / "verified_pairs.csv")
    if save_csv and rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"  {GREEN}✔ Saved {csv_path}{RESET}")

    return csv_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Unzip and verify LiTS dataset")
    parser.add_argument("--src", default="../LITS17", help="Source folder with .nii.zip files")
    parser.add_argument("--dst", default="data", help="Destination folder")
    args = parser.parse_args()
    unzip_lits(args.src, args.dst)
