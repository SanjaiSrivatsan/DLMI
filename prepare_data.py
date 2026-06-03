#!/usr/bin/env python3
"""
LiTS Dataset Preparation Script
================================
1. Moves the unzipped segmentations to `data/segmentations`.
2. Unzips all `volume-*.nii.zip` files to `data/volumes`.
3. Verifies alignment and file counts between volumes and segmentations.
"""

import os
import sys
import shutil
import zipfile
from pathlib import Path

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


def get_free_space_gb(path: Path) -> float:
    """Returns free disk space in GB."""
    stat = os.statvfs(path)
    return (stat.f_bavail * stat.f_frsize) / (1024 ** 3)


def main() -> None:
    project_dir = Path("/home/kali/Documents/DLMI").resolve()
    lits_dir = project_dir / "LITS17"
    data_dir = project_dir / "data"
    seg_dst_dir = data_dir / "segmentations"
    vol_dst_dir = data_dir / "volumes"

    print_header("LiTS Dataset Preparation & Structuring")
    print(f"  Project Directory: {project_dir}")
    print(f"  Data Directory:    {data_dir}")

    # Create target directories
    data_dir.mkdir(exist_ok=True)
    seg_dst_dir.mkdir(exist_ok=True)
    vol_dst_dir.mkdir(exist_ok=True)

    # ── Step 1: Move segmentations ───────────────────────────────────────────
    print_header("Step 1 — Organizing Segmentations")
    seg_src_dir = lits_dir / "segmentations_extracted"

    if seg_src_dir.exists() and any(seg_src_dir.iterdir()):
        print(f"Moving extracted segmentations from {seg_src_dir} to {seg_dst_dir}...")
        for item in seg_src_dir.iterdir():
            target_path = seg_dst_dir / item.name
            if not target_path.exists():
                shutil.move(str(item), str(target_path))
        
        # Clean up empty source folder
        try:
            seg_src_dir.rmdir()
            print_ok("Successfully moved segmentations and cleaned up old folder.")
        except Exception as e:
            print_warn(f"Moved segmentations, but could not remove empty source folder: {e}")
    else:
        # Check if already moved
        seg_count = len(list(seg_dst_dir.glob("*.nii")))
        if seg_count > 0:
            print_ok(f"Segmentations already structured in {seg_dst_dir} ({seg_count} files found).")
        else:
            print_err(f"No extracted segmentations found in either {seg_src_dir} or {seg_dst_dir}!")
            sys.exit(1)

    # ── Step 1.5: Clean up segmentation zip files to save space ────────────────
    print_header("Step 1.5 — Cleaning up Segmentation ZIPs")
    seg_zips = list(lits_dir.glob("segmentation-*.nii.zip"))
    if seg_zips:
        print(f"Deleting {len(seg_zips)} redundant segmentation ZIP files to free up space...")
        for zf in seg_zips:
            try:
                zf.unlink()
            except Exception as e:
                print_warn(f"Could not delete {zf.name}: {e}")
        print_ok("Segmentation ZIPs cleaned up successfully.")
    else:
        print_ok("No redundant segmentation ZIP files found (already cleaned up).")

    # ── Step 2: Unzip CT Volumes ─────────────────────────────────────────────
    print_header("Step 2 — Extracting CT Volumes")
    
    zip_files = sorted(
        lits_dir.glob("volume-*.nii.zip"),
        key=lambda p: int(p.stem.split("-")[1].split(".")[0])
    )

    # Let's clean up any zip files that have ALREADY been successfully extracted
    # to free up space before we resume the rest.
    already_extracted_zips = []
    remaining_zips = []
    for zf_path in zip_files:
        # Determine the name of the .nii file inside
        nii_name = zf_path.name.replace(".zip", "")
        nii_path = vol_dst_dir / nii_name
        if nii_path.exists() and nii_path.stat().st_size > 0:
            already_extracted_zips.append(zf_path)
        else:
            remaining_zips.append(zf_path)

    if already_extracted_zips:
        print(f"Cleaning up {len(already_extracted_zips)} ZIPs for already-extracted volumes...")
        for zf in already_extracted_zips:
            try:
                zf.unlink()
            except Exception as e:
                print_warn(f"Could not delete {zf.name}: {e}")
        print_ok(f"Cleaned up {len(already_extracted_zips)} ZIP files.")

    # Re-evaluate remaining zips after cleaning up
    zip_files = remaining_zips

    if not zip_files:
        # Check if already extracted
        vol_count = len(list(vol_dst_dir.glob("*.nii")))
        if vol_count > 0:
            print_ok(f"Volumes already extracted in {vol_dst_dir} ({vol_count} files found).")
        else:
            print_err(f"No volume-*.nii.zip files found in {lits_dir}!")
            sys.exit(1)

    extracted_count = 0
    skipped_count = 0

    for idx, zf_path in enumerate(zip_files):
        # Safety Check: Free disk space check
        free_space = get_free_space_gb(data_dir)
        if free_space < 1.5:  # Less than 1.5 GB free space remaining
            print_err(f"\nCRITICAL: Low disk space! Only {free_space:.2f} GB left on disk.")
            print_warn("Extraction has been paused to prevent filesystem crash.")
            print_warn("Please free up disk space before continuing.")
            sys.exit(1)

        try:
            with zipfile.ZipFile(zf_path, "r") as zf:
                nii_names = [n for n in zf.namelist() if n.endswith(".nii")]
                if not nii_names:
                    print_warn(f"{zf_path.name}: zip contains no .nii file — skipping")
                    continue
                
                extracted_this_file = False
                for name in nii_names:
                    target = vol_dst_dir / name
                    if target.exists() and target.stat().st_size > 0:
                        skipped_count += 1
                    else:
                        zf.extract(name, vol_dst_dir)
                        extracted_count += 1
                        extracted_this_file = True

            # If successfully extracted, delete the zip file to free space immediately!
            try:
                zf_path.unlink()
            except Exception as e:
                print_warn(f"\nCould not delete source zip {zf_path.name}: {e}")

            # Progress Reporting
            progress = (idx + 1) / len(zip_files) * 100
            print(f"\r  Progress: [{idx+1}/{len(zip_files)}] {progress:.1f}% | Extracted: {extracted_count} | Skipped: {skipped_count} | Free Space: {free_space:.1f} GB", end="", flush=True)

        except zipfile.BadZipFile:
            print(f"\n{RED}✘{RESET} {zf_path.name}: BAD ZIP — file is corrupted")
        except Exception as exc:
            print(f"\n{RED}✘{RESET} {zf_path.name}: extraction failed — {exc}")

    if zip_files:
        print() # Newline after progress bar
        print_ok(f"Volume extraction complete. Extracted: {extracted_count}, Skipped: {skipped_count}.")

    # ── Step 3: Verification ─────────────────────────────────────────────────
    print_header("Step 3 — Dataset Integrity & Verification")

    final_segs = sorted(seg_dst_dir.glob("*.nii"))
    final_vols = sorted(vol_dst_dir.glob("*.nii"))

    print(f"  Total Segmentations found: {BOLD}{len(final_segs)}{RESET}")
    print(f"  Total Volumes found:       {BOLD}{len(final_vols)}{RESET}")

    # Check matching numbers
    seg_indices = {int(f.stem.split("-")[1]) for f in final_segs if "-" in f.stem}
    vol_indices = {int(f.stem.split("-")[1]) for f in final_vols if "-" in f.stem}

    missing_vols = seg_indices - vol_indices
    missing_segs = vol_indices - seg_indices

    if missing_vols:
        print_err(f"Missing volumes for segmentations: {sorted(list(missing_vols))}")
    if missing_segs:
        print_err(f"Missing segmentations for volumes: {sorted(list(missing_segs))}")

    if not missing_vols and not missing_segs and len(final_segs) == len(final_vols):
        print_ok("Perfect alignment! Every volume has a matching segmentation mask.")
    else:
        print_warn("Mismatches found. Please check missing files listed above.")


if __name__ == "__main__":
    main()
