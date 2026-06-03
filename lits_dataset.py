import os
import glob
from pathlib import Path
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import random

class LiTSDataset(Dataset):
    """
    PyTorch Dataset for LiTS (Liver Tumour Segmentation) 2D Axial Slices.
    
    This dataset reads NIfTI volumes, extracts axial slices, applies HU windowing,
    and returns (image, mask) pairs. It filters out slices that do not contain
    any liver pixels to improve training efficiency.
    """
    def __init__(self, data_dir, mode='liver', augment=False, hu_min=-100, hu_max=400, vol_files=None):
        """
        Args:
            data_dir (str): Path to directory containing 'volumes' and 'segmentations' subfolders.
            mode (str): 'liver' (binary liver mask), 'tumour' (binary tumour mask), 
                        or 'multi' (3-channel mask: background, liver, tumour).
            augment (bool): If True, applies random horizontal flip, rotation, and brightness.
            hu_min (float): Lower bound for HU windowing.
            hu_max (float): Upper bound for HU windowing.
            vol_files (list): Optional list of volume file paths. If None, globs all in data_dir.
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.augment = augment
        self.hu_min = hu_min
        self.hu_max = hu_max
        
        self.vol_dir = self.data_dir / 'volumes'
        self.seg_dir = self.data_dir / 'segmentations'
        
        # Support case-level splitting by passing specific files
        if vol_files is not None:
            self.vol_files = vol_files
        else:
            self.vol_files = sorted(glob.glob(str(self.vol_dir / 'volume-*.nii*')))
        
        self.slice_index = []
        
        # Cache for currently loaded volume to avoid reloading for every slice
        self.current_vol_idx = -1
        self.current_vol_data = None
        self.current_seg_data = None
        
        self._build_index()

    def _build_index(self):
        """
        Scans all segmentation masks to build an index of valid slices 
        (slices containing liver tissue).
        Note: For large datasets, it is recommended to pre-compute and save this index.
        """
        print("Building slice index. Filtering out slices without liver...")
        for vol_path in self.vol_files:
            vol_name = Path(vol_path).name.replace('volume-', 'segmentation-')
            seg_path = self.seg_dir / vol_name
            
            if not seg_path.exists():
                # fallback for .nii vs .nii.gz mismatch
                if str(seg_path).endswith('.gz'):
                    seg_path = Path(str(seg_path)[:-3])
                else:
                    seg_path = Path(str(seg_path) + '.gz')
                    
            if not seg_path.exists():
                print(f"Warning: Segmentation not found for {vol_path}")
                continue
                
            # Load only the segmentation mask to find valid slices
            # memory mapping is used by default in nibabel if possible
            seg_img = nib.load(str(seg_path))
            seg_data = seg_img.get_fdata(dtype=np.float32)
            
            # Axial slices are along the 3rd dimension (z-axis)
            num_slices = seg_data.shape[2]
            
            for z in range(num_slices):
                slice_mask = seg_data[:, :, z]
                # Check if liver (1) or tumour (2) is present
                if np.any(slice_mask > 0): 
                    self.slice_index.append((vol_path, str(seg_path), z))
                    
        print(f"Found {len(self.slice_index)} valid axial slices containing liver/tumour.")

    def __len__(self):
        return len(self.slice_index)

    def _apply_augmentations(self, image, mask):
        """
        Applies consistent augmentations to both image and mask using torchvision functional API.
        """
        # Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
            
        # Random rotation (-10 to 10 degrees)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
            
        # Random brightness jitter (only applied to image)
        if random.random() > 0.5:
            brightness_factor = random.uniform(0.8, 1.2)
            image = TF.adjust_brightness(image, brightness_factor)
            
        return image, mask

    def __getitem__(self, idx):
        vol_path, seg_path, z = self.slice_index[idx]
        
        # Load volume if not already cached
        # This simple caching assumes sequential sampling works best, 
        # or that memory is large enough to keep one volume. 
        # For random sampling in DataLoader, consider pre-extracting slices to disk.
        if self.current_vol_idx != vol_path:
            vol_img = nib.load(vol_path)
            self.current_vol_data = vol_img.get_fdata(dtype=np.float32)
            
            seg_img = nib.load(seg_path)
            self.current_seg_data = seg_img.get_fdata(dtype=np.float32)
            
            self.current_vol_idx = vol_path
            
        # Extract 2D slice
        vol_slice = self.current_vol_data[:, :, z]
        seg_slice = self.current_seg_data[:, :, z]
        
        # HU Windowing and Normalization
        vol_slice = np.clip(vol_slice, self.hu_min, self.hu_max)
        vol_slice = (vol_slice - self.hu_min) / (self.hu_max - self.hu_min)
        
        # Prepare Mask
        if self.mode == 'liver':
            # Binary mask: liver (1) and tumour (2) -> both considered liver tissue (1)
            final_mask = (seg_slice > 0).astype(np.float32)
            final_mask = np.expand_dims(final_mask, axis=0) # (1, H, W)
            
        elif self.mode == 'tumour':
            # Binary mask: only tumour is 1, rest is 0
            final_mask = (seg_slice == 2).astype(np.float32)
            final_mask = np.expand_dims(final_mask, axis=0) # (1, H, W)
            
        elif self.mode == 'multi':
            # 3-channel one-hot encoded mask: background, liver, tumour
            bg_mask = (seg_slice == 0).astype(np.float32)
            liver_mask = (seg_slice == 1).astype(np.float32)
            tumour_mask = (seg_slice == 2).astype(np.float32)
            final_mask = np.stack([bg_mask, liver_mask, tumour_mask], axis=0) # (3, H, W)
            
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
            
        # Convert to PyTorch tensors (C, H, W)
        image_tensor = torch.from_numpy(vol_slice).unsqueeze(0).float() # (1, H, W)
        mask_tensor = torch.from_numpy(final_mask).float() # (C, H, W)
        
        if self.augment:
            image_tensor, mask_tensor = self._apply_augmentations(image_tensor, mask_tensor)
            
        return image_tensor, mask_tensor

# Example usage:
if __name__ == '__main__':
    from torch.utils.data import DataLoader
    
    # Initialize dataset
    data_dir = '/home/kali/Documents/DLMI/data'
    dataset = LiTSDataset(data_dir=data_dir, mode='multi', augment=True)
    
    # Create DataLoader
    # Note: num_workers > 0 might cause issues with the simple volume cache in __getitem__ 
    # unless you pre-extract slices to disk or adjust the caching strategy.
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    
    # Get a batch
    images, masks = next(iter(dataloader))
    print(f"Image batch shape: {images.shape}")
    print(f"Mask batch shape: {masks.shape}")
    print(f"Mask unique values (should be 0 and 1 for one-hot): {torch.unique(masks)}")
