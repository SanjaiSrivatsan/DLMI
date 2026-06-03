import os
import glob
import random
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from tqdm import tqdm

from unet import UNet

def compute_tumour_burden(liver_mask, tumour_mask, nifti_header):
    """
    Extracts voxel spacing from the NIfTI header and computes:
    - Total liver volume in cm³
    - Total tumour volume in cm³
    - Tumour burden (%)
    """
    # Extract spacing (pixdim[1], pixdim[2], pixdim[3] typically correspond to dx, dy, dz)
    # The header get_zooms() usually returns this directly in mm
    zooms = nifti_header.get_zooms()
    if len(zooms) >= 3:
        dx, dy, dz = zooms[:3]
    else:
        dx, dy, dz = 1.0, 1.0, 1.0
        
    voxel_vol_mm3 = float(dx * dy * dz)
    voxel_vol_cm3 = voxel_vol_mm3 / 1000.0  # 1 cm³ = 1000 mm³
    
    # Calculate voxel counts
    # Note: liver_mask might contain tumour voxels if liver_mask covers the whole liver including tumour.
    # We'll assume liver_mask is binary (1 for liver tissue + tumour, 0 otherwise)
    # or that we sum all non-zero pixels. 
    # For LiTS, GT liver is 1 and tumour is 2, so the whole organ is mask > 0.
    liver_voxels = np.sum(liver_mask > 0)
    tumour_voxels = np.sum(tumour_mask > 0)
    
    liver_vol_cm3 = liver_voxels * voxel_vol_cm3
    tumour_vol_cm3 = tumour_voxels * voxel_vol_cm3
    
    # Calculate Tumour Burden
    if liver_vol_cm3 > 0:
        tumour_burden_pct = (tumour_vol_cm3 / liver_vol_cm3) * 100.0
    else:
        tumour_burden_pct = 0.0
        
    return {
        'liver_vol_cm3': liver_vol_cm3,
        'tumour_vol_cm3': tumour_vol_cm3,
        'tumour_burden_pct': tumour_burden_pct
    }

def get_bounding_box(mask_3d, pad=10):
    """
    Computes a 3D bounding box around the non-zero pixels of mask_3d.
    Returns: z_min, z_max, y_min, y_max, x_min, x_max
    """
    # Find indices where mask is non-zero
    indices = np.where(mask_3d > 0)
    if len(indices[0]) == 0:
        # Empty mask, return full volume bounds or zeros
        return 0, mask_3d.shape[2], 0, mask_3d.shape[0], 0, mask_3d.shape[1]
        
    y_min, y_max = np.min(indices[0]), np.max(indices[0])
    x_min, x_max = np.min(indices[1]), np.max(indices[1])
    z_min, z_max = np.min(indices[2]), np.max(indices[2])
    
    # Apply padding and clip to bounds
    h, w, d = mask_3d.shape
    y_min = max(0, y_min - pad)
    y_max = min(h, y_max + pad + 1)
    x_min = max(0, x_min - pad)
    x_max = min(w, x_max + pad + 1)
    z_min = max(0, z_min - pad)
    z_max = min(d, z_max + pad + 1)
    
    return z_min, z_max, y_min, y_max, x_min, x_max

def run_inference_slice_by_slice(vol_data, model, device, batch_size=16, hu_min=-100, hu_max=400):
    """
    Runs a 2D U-Net over a 3D volume slice-by-slice.
    vol_data shape: (H, W, D)
    """
    h, w, d = vol_data.shape
    predicted_mask = np.zeros((h, w, d), dtype=np.uint8)
    
    # Window and Normalize the entire volume
    vol_norm = np.clip(vol_data, hu_min, hu_max)
    vol_norm = (vol_norm - hu_min) / (hu_max - hu_min)
    
    model.eval()
    with torch.no_grad():
        for z_start in range(0, d, batch_size):
            z_end = min(z_start + batch_size, d)
            # Extract batch of slices: shape (H, W, Batch)
            batch_slices = vol_norm[:, :, z_start:z_end]
            # Reshape to (Batch, 1, H, W)
            batch_slices = np.transpose(batch_slices, (2, 0, 1))
            batch_slices = np.expand_dims(batch_slices, axis=1)
            
            tensor_batch = torch.from_numpy(batch_slices).float().to(device)
            logits = model(tensor_batch)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).cpu().numpy().astype(np.uint8)
            
            # preds shape: (Batch, 1, H, W). Map back to (H, W, Batch)
            preds = np.squeeze(preds, axis=1)
            preds = np.transpose(preds, (1, 2, 0))
            
            predicted_mask[:, :, z_start:z_end] = preds
            
    return predicted_mask

def compute_dice(pred, gt):
    """Computes Dice score between two binary masks."""
    intersection = np.sum(pred * gt)
    union = np.sum(pred) + np.sum(gt)
    if union == 0:
        return 1.0 # Both empty
    return 2.0 * intersection / union

def main():
    data_dir = '/home/kali/Documents/DLMI/data'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load validation cases (same deterministic split as training)
    all_volumes = sorted(glob.glob(os.path.join(data_dir, 'volumes', 'volume-*.nii*')))
    random.seed(42)
    random.shuffle(all_volumes)
    split_idx = int(0.8 * len(all_volumes))
    val_vols = all_volumes[split_idx:]
    
    print(f"Evaluating on {len(val_vols)} validation cases using device: {device}")
    
    # Load Models
    liver_model_path = 'checkpoints/best_liver_unet.pth'
    tumour_model_path = 'checkpoints/best_tumour_unet.pth'
    
    liver_model = UNet(n_channels=1, n_classes=1, depth=4).to(device)
    if os.path.exists(liver_model_path):
        liver_model.load_state_dict(torch.load(liver_model_path, map_location=device))
        print("Loaded Stage 1 Liver Model.")
    else:
        print(f"Warning: Liver model checkpoint not found at {liver_model_path}. Using random weights.")
        
    tumour_model = UNet(n_channels=1, n_classes=1, depth=4).to(device)
    has_tumour_model = os.path.exists(tumour_model_path)
    if has_tumour_model:
        tumour_model.load_state_dict(torch.load(tumour_model_path, map_location=device))
        print("Loaded Stage 2 Tumour Model.")
    else:
        print(f"Warning: Tumour model checkpoint not found at {tumour_model_path}. Will output empty tumour masks to proceed with evaluation.")
        
    # Metrics tracking
    results = []
    
    for vol_path in tqdm(val_vols, desc="Processing cases"):
        case_id = os.path.basename(vol_path).replace('.nii', '').replace('.gz', '')
        
        # Load GT Volume and Mask
        vol_img = nib.load(vol_path)
        vol_data = vol_img.get_fdata(dtype=np.float32)
        nifti_header = vol_img.header
        
        seg_path = vol_path.replace('volumes', 'segmentations').replace('volume-', 'segmentation-')
        if not os.path.exists(seg_path):
            if seg_path.endswith('.gz'):
                seg_path = seg_path[:-3]
            else:
                seg_path = seg_path + '.gz'
                
        seg_img = nib.load(seg_path)
        seg_data = seg_img.get_fdata(dtype=np.uint8)
        
        # GT Masks
        gt_liver = (seg_data > 0).astype(np.uint8)
        gt_tumour = (seg_data == 2).astype(np.uint8)
        
        # Stage 1: Liver Detection
        pred_liver = run_inference_slice_by_slice(vol_data, liver_model, device)
        
        # Stage 2: Tumour Detection
        pred_tumour = np.zeros_like(vol_data, dtype=np.uint8)
        
        if has_tumour_model:
            z_min, z_max, y_min, y_max, x_min, x_max = get_bounding_box(pred_liver, pad=10)
            
            # Check if liver was found
            if (z_max > z_min) and (y_max > y_min) and (x_max > x_min):
                cropped_vol = vol_data[y_min:y_max, x_min:x_max, z_min:z_max]
                
                # Padding might make the shape incompatible with U-Net downsampling (must be multiple of 16 for depth=4)
                # We can pad to nearest multiple of 16
                h, w, d = cropped_vol.shape
                pad_y = (16 - (h % 16)) % 16
                pad_x = (16 - (w % 16)) % 16
                
                if pad_y > 0 or pad_x > 0:
                    cropped_vol_padded = np.pad(cropped_vol, ((0, pad_y), (0, pad_x), (0, 0)), mode='constant', constant_values=-1024)
                else:
                    cropped_vol_padded = cropped_vol
                    
                # Run Tumour Model
                cropped_tumour_pred_padded = run_inference_slice_by_slice(cropped_vol_padded, tumour_model, device)
                
                # Remove padding
                cropped_tumour_pred = cropped_tumour_pred_padded[:h, :w, :]
                
                # Reconstruct back to full volume
                pred_tumour[y_min:y_max, x_min:x_max, z_min:z_max] = cropped_tumour_pred
                
                # Constrain tumour predictions to be within the liver prediction
                pred_tumour = pred_tumour * pred_liver

        # Calculate metrics
        liver_dice = compute_dice(pred_liver, gt_liver)
        tumour_dice = compute_dice(pred_tumour, gt_tumour)
        
        gt_stats = compute_tumour_burden(gt_liver, gt_tumour, nifti_header)
        pred_stats = compute_tumour_burden(pred_liver, pred_tumour, nifti_header)
        
        burden_error = abs(gt_stats['tumour_burden_pct'] - pred_stats['tumour_burden_pct'])
        
        results.append({
            'case_id': case_id,
            'liver_dice': liver_dice,
            'tumour_dice': tumour_dice,
            'gt_burden': gt_stats['tumour_burden_pct'],
            'pred_burden': pred_stats['tumour_burden_pct'],
            'burden_error': burden_error
        })
        
    # Print Summary Table
    print("\n" + "="*85)
    print(f"{'Case ID':<15} | {'Liver Dice':<10} | {'Tumour Dice':<11} | {'GT Burden %':<11} | {'Pred Burden %':<13} | {'Burden Error %':<13}")
    print("-" * 85)
    
    total_ld = 0.0
    total_td = 0.0
    total_mae = 0.0
    
    for res in results:
        print(f"{res['case_id']:<15} | {res['liver_dice']:<10.4f} | {res['tumour_dice']:<11.4f} | {res['gt_burden']:<11.2f} | {res['pred_burden']:<13.2f} | {res['burden_error']:<13.2f}")
        total_ld += res['liver_dice']
        total_td += res['tumour_dice']
        total_mae += res['burden_error']
        
    n = len(results)
    if n > 0:
        print("-" * 85)
        print(f"{'AVERAGES':<15} | {total_ld/n:<10.4f} | {total_td/n:<11.4f} | {'-':<11} | {'-':<13} | {total_mae/n:<13.2f}")
    print("=" * 85 + "\n")

if __name__ == '__main__':
    main()
