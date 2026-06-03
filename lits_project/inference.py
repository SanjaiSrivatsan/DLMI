"""
inference.py — Two-Stage Inference Pipeline
=============================================
Stage 1: Liver U-Net on full axial slices → 3D liver mask → bounding box.
Stage 2: Tumour U-Net on cropped slices → map back to full volume.
Saves both masks as .nii.gz with original affine/header.
"""

import os
import argparse
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

from model import UNet


class TwoStagePredictor:
    """
    Two-stage liver + tumour inference pipeline.

    Parameters
    ----------
    stage1_ckpt : str
        Path to liver U-Net checkpoint.
    stage2_ckpt : str
        Path to tumour U-Net checkpoint (or None to skip).
    device : torch.device
        Computation device.
    depth : int
        U-Net depth.
    base_features : int
        U-Net base channel count.
    hu_min, hu_max : float
        HU windowing bounds.
    bbox_pad : int
        Bounding box padding in voxels.
    """

    def __init__(self, stage1_ckpt, stage2_ckpt=None, device=None,
                 depth=4, base_features=32, hu_min=-100, hu_max=400, bbox_pad=10):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.bbox_pad = bbox_pad

        # Stage 1
        self.liver_model = UNet(1, 1, depth, base_features).to(self.device)
        self.liver_model.load_state_dict(torch.load(stage1_ckpt, map_location=self.device))
        self.liver_model.eval()

        # Stage 2
        self.has_tumour_model = stage2_ckpt is not None and os.path.exists(stage2_ckpt)
        if self.has_tumour_model:
            self.tumour_model = UNet(1, 1, depth, base_features).to(self.device)
            self.tumour_model.load_state_dict(torch.load(stage2_ckpt, map_location=self.device))
            self.tumour_model.eval()

    def _window_normalise(self, vol):
        """HU window and min-max normalise."""
        vol = np.clip(vol, self.hu_min, self.hu_max)
        return ((vol - self.hu_min) / (self.hu_max - self.hu_min)).astype(np.float32)

    def _predict_slices(self, vol_norm, model, batch_size=16):
        """Run a U-Net on a 3D volume slice by slice (batched)."""
        h, w, d = vol_norm.shape
        mask = np.zeros((h, w, d), dtype=np.uint8)
        with torch.no_grad():
            for z0 in range(0, d, batch_size):
                z1 = min(z0 + batch_size, d)
                batch = vol_norm[:, :, z0:z1].transpose(2, 0, 1)[:, None]
                tensor = torch.from_numpy(batch).float().to(self.device)
                logits = model(tensor)
                preds = (torch.sigmoid(logits) > 0.5).cpu().numpy().astype(np.uint8)
                mask[:, :, z0:z1] = preds[:, 0].transpose(1, 2, 0)
        return mask

    def _get_bbox(self, mask):
        """Compute 3D bounding box with padding."""
        coords = np.where(mask > 0)
        if len(coords[0]) == 0:
            return None
        h, w, d = mask.shape
        return {
            "y_min": max(0, int(np.min(coords[0])) - self.bbox_pad),
            "y_max": min(h, int(np.max(coords[0])) + self.bbox_pad + 1),
            "x_min": max(0, int(np.min(coords[1])) - self.bbox_pad),
            "x_max": min(w, int(np.max(coords[1])) + self.bbox_pad + 1),
            "z_min": max(0, int(np.min(coords[2])) - self.bbox_pad),
            "z_max": min(d, int(np.max(coords[2])) + self.bbox_pad + 1),
        }

    def run(self, volume_nii_path):
        """
        Run full two-stage inference on a CT volume.

        Returns
        -------
        liver_mask : np.ndarray (H, W, D), uint8
        tumour_mask : np.ndarray (H, W, D), uint8
        nii_img : nib.Nifti1Image (for header/affine)
        """
        nii_img = nib.load(volume_nii_path)
        vol = nii_img.get_fdata(dtype=np.float32)
        vol_norm = self._window_normalise(vol)

        # Stage 1 — Liver
        liver_mask = self._predict_slices(vol_norm, self.liver_model)

        # Stage 2 — Tumour
        tumour_mask = np.zeros_like(liver_mask)
        if self.has_tumour_model:
            bbox = self._get_bbox(liver_mask)
            if bbox is not None:
                crop = vol_norm[bbox["y_min"]:bbox["y_max"],
                                bbox["x_min"]:bbox["x_max"],
                                bbox["z_min"]:bbox["z_max"]]
                # Pad to multiple of 16
                h, w, _ = crop.shape
                ph = (16 - h % 16) % 16
                pw = (16 - w % 16) % 16
                if ph or pw:
                    crop = np.pad(crop, ((0, ph), (0, pw), (0, 0)), constant_values=0)
                tumour_crop = self._predict_slices(crop, self.tumour_model)
                tumour_crop = tumour_crop[:h, :w, :]
                tumour_mask[bbox["y_min"]:bbox["y_max"],
                            bbox["x_min"]:bbox["x_max"],
                            bbox["z_min"]:bbox["z_max"]] = tumour_crop
                tumour_mask *= liver_mask  # constrain to liver

        return liver_mask, tumour_mask, nii_img

    @staticmethod
    def save_predictions(liver_mask, tumour_mask, original_nii, out_dir):
        """Save masks as .nii.gz preserving original affine and header."""
        os.makedirs(out_dir, exist_ok=True)
        affine = original_nii.affine
        header = original_nii.header

        liver_nii = nib.Nifti1Image(liver_mask.astype(np.uint8), affine, header)
        nib.save(liver_nii, os.path.join(out_dir, "pred_liver.nii.gz"))

        tumour_nii = nib.Nifti1Image(tumour_mask.astype(np.uint8), affine, header)
        nib.save(tumour_nii, os.path.join(out_dir, "pred_tumour.nii.gz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-stage LiTS inference")
    parser.add_argument("--volume", required=True, help="Path to CT volume .nii file")
    parser.add_argument("--stage1", default="checkpoints/stage1_best.pth")
    parser.add_argument("--stage2", default="checkpoints/stage2_best.pth")
    parser.add_argument("--outdir", default="outputs/predictions")
    args = parser.parse_args()

    predictor = TwoStagePredictor(args.stage1, args.stage2)
    liver, tumour, nii = predictor.run(args.volume)
    predictor.save_predictions(liver, tumour, nii, args.outdir)
    print(f"Liver voxels: {liver.sum():,}, Tumour voxels: {tumour.sum():,}")
