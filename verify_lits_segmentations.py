#!/usr/bin/env python3
"""
LiTS Segmentation Mask Verification Script
============================================
Unzips all segmentation-*.nii.zip files, loads them with nibabel,
and reports shape, voxel spacing, unique labels, and tumour presence.

Usage:
    python verify_lits_segmentations.py [--src SRC_DIR] [--dst DST_DIR]

Defaults:
    --src  ./LITS17
    --dst  ./LITS17/segmentations_extracted
"""

import argparse
import os
import sys
import zipfile
import glob
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np


# ── Colour helpers (ANSI) ────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def print_header(msg: str) -> None:
    print(f"\n{BOLD}{CYAN}{'═' * 70}")
    print(f"  {msg}")
    print(f"{'═' * 70}{RESET}\n")


def print_ok(msg: str) -> None:
    print(f"  {GREEN}✔{RESET} {msg}")


def print_warn(msg: str) -> None:
    print(f"  {YELLOW}⚠{RESET} {msg}")


def print_err(msg: str) -> None:
    print(f"  {RED}✘{RESET} {msg}")


# ── Step 1: Unzip ────────────────────────────────────────────────────────────
def unzip_all(src_dir: Path, dst_dir: Path) -> list[Path]:
    """
    Unzip every segmentation-*.nii.zip in *src_dir* into *dst_dir*.
    Returns a sorted list of expected .nii paths (whether extraction succeeded or not).
    """
    dst_dir.mkdir(parents=True, exist_ok=True)

    zip_files = sorted(
        src_dir.glob("segmentation-*.nii.zip"),
        key=lambda p: int(p.stem.split("-")[1].split(".")[0]),
    )

    if not zip_files:
        print_err(f"No segmentation-*.nii.zip files found in {src_dir}")
        sys.exit(1)

    print_header(f"Step 1 — Extracting {len(zip_files)} zip files → {dst_dir}")

    extracted: list[Path] = []
    for zf_path in zip_files:
        try:
            with zipfile.ZipFile(zf_path, "r") as zf:
                # Each zip should contain exactly one .nii file
                nii_names = [n for n in zf.namelist() if n.endswith(".nii")]
                if not nii_names:
                    print_warn(f"{zf_path.name}: zip contains no .nii file — skipping")
                    continue
                for name in nii_names:
                    target = dst_dir / name
                    if target.exists():
                        # Already extracted — skip to avoid re-work
                        pass
                    else:
                        zf.extract(name, dst_dir)
                    extracted.append(target)
        except zipfile.BadZipFile:
            print_err(f"{zf_path.name}: BAD ZIP — file is corrupted")
        except Exception as exc:
            print_err(f"{zf_path.name}: extraction failed — {exc}")

    print_ok(f"{len(extracted)} .nii files ready in {dst_dir}")
    return sorted(extracted)


# ── Steps 2-5: Verify ────────────────────────────────────────────────────────
def verify_files(nii_paths: list[Path]) -> None:
    """
    For every .nii file:
      • load with nibabel
      • print filename, shape, voxel spacing, unique labels
      • track tumour count and corrupted files
    """
    print_header(f"Step 2–5 — Verifying {len(nii_paths)} NIfTI files")

    corrupted: list[str]   = []
    missing:   list[str]   = []
    tumour_count: int      = 0
    unexpected_labels: list[tuple[str, list[int]]] = []
    total_ok: int          = 0

    EXPECTED_LABELS = {0, 1, 2}  # background, liver, tumour

    for nii_path in nii_paths:
        fname = nii_path.name

        # ── existence check ──────────────────────────────────────────────
        if not nii_path.exists():
            print_err(f"{fname}: FILE MISSING")
            missing.append(fname)
            continue

        # ── load with nibabel ────────────────────────────────────────────
        try:
            img  = nib.load(str(nii_path))
            data = img.get_fdata(dtype=np.float32)
        except Exception as exc:
            print_err(f"{fname}: LOAD FAILED — {exc}")
            corrupted.append(fname)
            continue

        shape   = img.shape
        spacing = tuple(round(float(s), 4) for s in img.header.get_zooms())
        unique  = sorted(int(v) for v in np.unique(data))
        has_tumour = 2 in unique

        if has_tumour:
            tumour_count += 1

        # ── flag unexpected labels ───────────────────────────────────────
        label_set = set(unique)
        if not label_set.issubset(EXPECTED_LABELS):
            unexpected_labels.append((fname, unique))

        total_ok += 1

        # ── per-file report ──────────────────────────────────────────────
        label_str = ", ".join(str(u) for u in unique)
        tumour_marker = f"  {GREEN}[tumour ✔]{RESET}" if has_tumour else ""
        warn_marker   = f"  {YELLOW}[unexpected labels!]{RESET}" if not label_set.issubset(EXPECTED_LABELS) else ""
        print(
            f"  {fname:<30s}  shape={str(shape):<22s}  "
            f"spacing={str(spacing):<28s}  labels=[{label_str}]"
            f"{tumour_marker}{warn_marker}"
        )

    # ── Summary ──────────────────────────────────────────────────────────────
    print_header("Summary")

    print(f"  Total files processed : {BOLD}{total_ok}{RESET}")
    print(f"  Files with tumour (2) : {BOLD}{tumour_count}{RESET}  /  {total_ok}")
    print(f"  Liver-only (no tumour): {BOLD}{total_ok - tumour_count}{RESET}")

    if missing:
        print(f"\n  {RED}Missing files ({len(missing)}):{RESET}")
        for m in missing:
            print(f"    • {m}")

    if corrupted:
        print(f"\n  {RED}Corrupted / unreadable files ({len(corrupted)}):{RESET}")
        for c in corrupted:
            print(f"    • {c}")

    if unexpected_labels:
        print(f"\n  {YELLOW}Files with unexpected label values ({len(unexpected_labels)}):{RESET}")
        for fname, labels in unexpected_labels:
            print(f"    • {fname}: {labels}")

    if not missing and not corrupted and not unexpected_labels:
        print(f"\n  {GREEN}{BOLD}All files passed validation ✔{RESET}")
    else:
        print(f"\n  {YELLOW}{BOLD}Some issues found — review above{RESET}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify LiTS segmentation masks (.nii.zip → nibabel check)"
    )
    parser.add_argument(
        "--src",
        type=str,
        default="./LITS17",
        help="Folder containing segmentation-*.nii.zip files",
    )
    parser.add_argument(
        "--dst",
        type=str,
        default="./LITS17/segmentations_extracted",
        help="Target folder for extracted .nii files",
    )
    args = parser.parse_args()

    src_dir = Path(args.src).resolve()
    dst_dir = Path(args.dst).resolve()

    print_header("LiTS Segmentation Mask Verification")
    print(f"  Source : {src_dir}")
    print(f"  Target : {dst_dir}")

    nii_paths = unzip_all(src_dir, dst_dir)
    verify_files(nii_paths)


if __name__ == "__main__":
    main()
