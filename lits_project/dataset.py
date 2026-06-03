"""
dataset.py — LiTS PyTorch Dataset for 2D Axial Slice Segmentation
===================================================================
Supports mode='liver' (binary liver vs background) and mode='tumour'
(binary tumour vs non-tumour within liver crop).
"""

import csv
import random
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from pathlib import Path


class LiTSDataset(Dataset):
    """
    PyTorch Dataset for LiTS 2D axial slices.

    Parameters
    ----------
    csv_path : str
        Path to verified_pairs.csv produced by utils.unzip_lits().
    mode : str
        'liver' — binary liver mask (label>0 → 1), filters no-liver slices.
        'tumour' — binary tumour mask (label==2 → 1), uses liver bounding box crop.
    augment : bool
        Apply random augmentations during training.
    case_indices : list[int] or None
        Subset of case indices to include (for train/val split).
    hu_min, hu_max : float
        HU windowing bounds.
    target_size : int or None
        If set, resizes slices to (target_size, target_size).
    """

    def __init__(self, csv_path, mode="liver", augment=False, case_indices=None,
                 hu_min=-100, hu_max=400, target_size=None):
        self.mode = mode
        self.augment = augment
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.target_size = target_size

        # Parse CSV
        self.cases = []
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                idx = int(row["index"])
                if case_indices is not None and idx not in case_indices:
                    continue
                self.cases.append(row)

        # Build slice index: list of (case_row, slice_z)
        self.slice_index = []
        self._voxel_spacings = {}
        self._build_index()

    def _build_index(self):
        """Scan all cases and build valid slice index."""
        print(f"  Building slice index (mode={self.mode})...")
        for row in self.cases:
            seg_path = row["seg_path"]
            vol_path = row["volume_path"]
            idx = int(row["index"])

            try:
                seg_img = nib.load(seg_path)
                seg_data = seg_img.get_fdata(dtype=np.float32)
                vol_img = nib.load(vol_path)
                zooms = vol_img.header.get_zooms()
                self._voxel_spacings[idx] = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
            except Exception as e:
                print(f"    Warning: skipping case {idx}: {e}")
                continue

            num_slices = seg_data.shape[2]

            if self.mode == "liver":
                for z in range(num_slices):
                    if np.any(seg_data[:, :, z] > 0):
                        self.slice_index.append((row, z, None))
            elif self.mode == "tumour":
                # Find liver bounding box for this case
                liver_mask = (seg_data > 0)
                if not np.any(liver_mask):
                    continue
                coords = np.where(liver_mask)
                bbox = {
                    "y_min": max(0, int(np.min(coords[0])) - 10),
                    "y_max": min(seg_data.shape[0], int(np.max(coords[0])) + 11),
                    "x_min": max(0, int(np.min(coords[1])) - 10),
                    "x_max": min(seg_data.shape[1], int(np.max(coords[1])) + 11),
                    "z_min": max(0, int(np.min(coords[2]))),
                    "z_max": min(seg_data.shape[2], int(np.max(coords[2])) + 1),
                }
                for z in range(bbox["z_min"], bbox["z_max"]):
                    self.slice_index.append((row, z, bbox))
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

        print(f"  Found {len(self.slice_index)} valid slices.")

    def __len__(self):
        return len(self.slice_index)

    def get_voxel_spacing(self, case_idx):
        """Return (dx, dy, dz) voxel spacing in mm for a case index."""
        return self._voxel_spacings.get(case_idx, (1.0, 1.0, 1.0))

    def _apply_augmentations(self, image, mask):
        """Apply geometric and intensity augmentations consistently."""
        # Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        # Random vertical flip
        if random.random() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)
        # Random rotation ±15°
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
        # Random brightness jitter ±10%
        if random.random() > 0.5:
            factor = random.uniform(0.9, 1.1)
            image = TF.adjust_brightness(image, factor)
        # Random contrast jitter ±10%
        if random.random() > 0.5:
            factor = random.uniform(0.9, 1.1)
            image = TF.adjust_contrast(image, factor)
        return image, mask

    def __getitem__(self, idx):
        row, z, bbox = self.slice_index[idx]

        vol_data = nib.load(row["volume_path"]).get_fdata(dtype=np.float32)
        seg_data = nib.load(row["seg_path"]).get_fdata(dtype=np.float32)

        vol_slice = vol_data[:, :, z]
        seg_slice = seg_data[:, :, z]

        # HU windowing and normalisation
        vol_slice = np.clip(vol_slice, self.hu_min, self.hu_max)
        vol_slice = (vol_slice - self.hu_min) / (self.hu_max - self.hu_min)

        if self.mode == "liver":
            mask_slice = (seg_slice > 0).astype(np.float32)
        elif self.mode == "tumour":
            # Crop to liver bounding box
            vol_slice = vol_slice[bbox["y_min"]:bbox["y_max"], bbox["x_min"]:bbox["x_max"]]
            seg_slice = seg_slice[bbox["y_min"]:bbox["y_max"], bbox["x_min"]:bbox["x_max"]]
            mask_slice = (seg_slice == 2).astype(np.float32)
        else:
            mask_slice = seg_slice

        # Convert to tensors (1, H, W)
        image_t = torch.from_numpy(vol_slice).unsqueeze(0).float()
        mask_t = torch.from_numpy(mask_slice).unsqueeze(0).float()

        # Resize if needed
        if self.target_size is not None:
            image_t = TF.resize(image_t, [self.target_size, self.target_size],
                                antialias=True)
            mask_t = TF.resize(mask_t, [self.target_size, self.target_size],
                               interpolation=TF.InterpolationMode.NEAREST)

        # Augmentations
        if self.augment:
            image_t, mask_t = self._apply_augmentations(image_t, mask_t)

        return image_t, mask_t


def get_train_val_indices(csv_path, val_ratio=0.2, seed=42):
    """
    Split case indices into train and val sets (case-level, no leakage).

    Returns
    -------
    train_indices, val_indices : list[int], list[int]
    """
    indices = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            indices.append(int(row["index"]))

    random.seed(seed)
    random.shuffle(indices)
    split = int(len(indices) * (1 - val_ratio))
    return indices[:split], indices[split:]
