import json

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.9.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

def add_md(text):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\\n" for line in text.split("\\n")]
    })

def add_code(text):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\\n" for line in text.split("\\n")]
    })

add_md("# Two-Stage Liver & Tumour Segmentation Pipeline\\nThis notebook contains the complete source code for the cascaded 2D U-Net pipeline.")

add_md("## 1. Environment Setup")
add_code("!pip install torch torchvision numpy scipy scikit-image nibabel matplotlib pandas tqdm scikit-learn --break-system-packages")

add_md("## 2. Imports and Configuration")
add_code('''import os
import csv
import glob
import random
import warnings
import numpy as np
import nibabel as nib
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure
from scipy import ndimage
from tqdm.notebook import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF

# --- Configuration ---
class Config:
    src_folder = "../LITS17"
    data_dir = "data"
    csv_path = "data/verified_pairs.csv"
    checkpoints_dir = "checkpoints"
    outputs_dir = "outputs"
    
    # Stage 1
    s1_epochs = 50
    s1_batch_size = 16
    s1_lr = 1e-4
    s1_pos_weight = 9.0
    
    # Stage 2
    s2_epochs = 60
    s2_batch_size = 8
    s2_lr = 1e-4
    s2_pos_weight = 20.0
    s2_target_size = 256
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
for d in [Config.data_dir, Config.checkpoints_dir, Config.outputs_dir, "outputs/predictions"]:
    os.makedirs(d, exist_ok=True)
    
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)
print(f"Using device: {Config.device}")
''')

add_md("## 3. Dataset Extraction")
add_code('''import zipfile
def unzip_lits(src_folder, dest_folder):
    src = Path(src_folder)
    dst = Path(dest_folder)
    vol_dst, seg_dst = dst / "volumes", dst / "segmentations"
    vol_dst.mkdir(parents=True, exist_ok=True)
    seg_dst.mkdir(parents=True, exist_ok=True)
    
    zip_files = sorted(src.glob("*.nii.zip"))
    if not zip_files:
        print("No zips found. Skipping extraction.")
        return
        
    for zf_path in zip_files:
        prefix = "volumes" if zf_path.name.startswith("volume-") else "segmentations"
        target_dir = vol_dst if prefix == "volumes" else seg_dst
        try:
            with zipfile.ZipFile(zf_path, "r") as zf:
                for name in [n for n in zf.namelist() if n.endswith(".nii")]:
                    if not (target_dir / name).exists():
                        zf.extract(name, target_dir)
        except Exception as e:
            print(f"Error extracting {zf_path}: {e}")
            
    # Verify and build CSV
    vol_files = {int(p.stem.split("-")[1]): p for p in sorted(vol_dst.glob("volume-*.nii*"))}
    seg_files = {int(p.stem.split("-")[1]): p for p in sorted(seg_dst.glob("segmentation-*.nii*"))}
    
    rows = []
    for idx in sorted(set(vol_files.keys()) & set(seg_files.keys())):
        try:
            v_img, s_img = nib.load(str(vol_files[idx])), nib.load(str(seg_files[idx]))
            zooms = v_img.header.get_zooms()
            has_tumour = bool(np.any(s_img.get_fdata(dtype=np.float32) == 2))
            rows.append({
                "index": idx, "volume_path": str(vol_files[idx]), "seg_path": str(seg_files[idx]),
                "spacing_x": float(zooms[0]), "spacing_y": float(zooms[1]), "spacing_z": float(zooms[2]),
                "has_tumour": has_tumour
            })
        except Exception as e:
            pass
            
    if rows:
        with open(Config.csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {Config.csv_path} with {len(rows)} verified pairs.")

unzip_lits(Config.src_folder, Config.data_dir)
''')

add_md("## 4. Dataset Class")
add_code('''class LiTSDataset(Dataset):
    def __init__(self, csv_path, mode="liver", augment=False, case_indices=None, hu_min=-100, hu_max=400, target_size=None):
        self.mode, self.augment = mode, augment
        self.hu_min, self.hu_max, self.target_size = hu_min, hu_max, target_size
        self.cases, self.slice_index = [], []
        
        with open(csv_path, "r") as f:
            for row in csv.DictReader(f):
                if case_indices is None or int(row["index"]) in case_indices:
                    self.cases.append(row)
                    
        for row in self.cases:
            seg_data = nib.load(row["seg_path"]).get_fdata(dtype=np.float32)
            if self.mode == "liver":
                for z in range(seg_data.shape[2]):
                    if np.any(seg_data[:,:,z] > 0):
                        self.slice_index.append((row, z, None))
            elif self.mode == "tumour":
                liver_mask = (seg_data > 0)
                if np.any(liver_mask):
                    c = np.where(liver_mask)
                    bbox = {"y_min": max(0, int(np.min(c[0]))-10), "y_max": min(seg_data.shape[0], int(np.max(c[0]))+11),
                            "x_min": max(0, int(np.min(c[1]))-10), "x_max": min(seg_data.shape[1], int(np.max(c[1]))+11),
                            "z_min": max(0, int(np.min(c[2]))), "z_max": min(seg_data.shape[2], int(np.max(c[2]))+1)}
                    for z in range(bbox["z_min"], bbox["z_max"]):
                        self.slice_index.append((row, z, bbox))

    def __len__(self): return len(self.slice_index)

    def _augment(self, img, mask):
        if random.random() > 0.5: img, mask = TF.hflip(img), TF.hflip(mask)
        if random.random() > 0.5: img, mask = TF.vflip(img), TF.vflip(mask)
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            img, mask = TF.rotate(img, angle), TF.rotate(mask, angle)
        if random.random() > 0.5: img = TF.adjust_brightness(img, random.uniform(0.9, 1.1))
        if random.random() > 0.5: img = TF.adjust_contrast(img, random.uniform(0.9, 1.1))
        return img, mask

    def __getitem__(self, idx):
        row, z, bbox = self.slice_index[idx]
        vol = nib.load(row["volume_path"]).get_fdata(dtype=np.float32)[:,:,z]
        seg = nib.load(row["seg_path"]).get_fdata(dtype=np.float32)[:,:,z]
        
        vol = np.clip(vol, self.hu_min, self.hu_max)
        vol = (vol - self.hu_min) / (self.hu_max - self.hu_min)
        
        if self.mode == "liver":
            mask = (seg > 0).astype(np.float32)
        else:
            vol = vol[bbox["y_min"]:bbox["y_max"], bbox["x_min"]:bbox["x_max"]]
            mask = (seg[bbox["y_min"]:bbox["y_max"], bbox["x_min"]:bbox["x_max"]] == 2).astype(np.float32)
            
        img_t = torch.from_numpy(vol).unsqueeze(0).float()
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()
        
        if self.target_size:
            img_t = TF.resize(img_t, [self.target_size]*2, antialias=True)
            mask_t = TF.resize(mask_t, [self.target_size]*2, interpolation=TF.InterpolationMode.NEAREST)
            
        if self.augment: img_t, mask_t = self._augment(img_t, mask_t)
        return img_t, mask_t

def get_splits(csv_path, val_ratio=0.2):
    indices = [int(r["index"]) for r in csv.DictReader(open(csv_path))]
    random.shuffle(indices)
    s = int(len(indices)*(1-val_ratio))
    return indices[:s], indices[s:]
''')

add_md("## 5. Model Architecture (U-Net)")
add_code('''class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x): return self.net(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))
    def forward(self, x): return self.net(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True), nn.Conv2d(in_ch, in_ch//2, 1))
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
        if dy > 0 or dx > 0: x1 = F.pad(x1, [dx//2, dx-dx//2, dy//2, dy-dy//2])
        return self.conv(torch.cat([x2, x1], dim=1))

class UNet(nn.Module):
    def __init__(self, in_channels=1, n_classes=1, depth=4, base_features=32):
        super().__init__()
        self.inc = DoubleConv(in_channels, base_features)
        self.downs = nn.ModuleList([Down(base_features * (2**i), base_features * (2**(i+1))) for i in range(depth)])
        self.ups = nn.ModuleList([Up(base_features * (2**(i+1)), base_features * (2**i)) for i in reversed(range(depth))])
        self.outc = nn.Conv2d(base_features, n_classes, 1)
        
    def forward(self, x):
        skips = [self.inc(x)]
        for down in self.downs: skips.append(down(skips[-1]))
        x = skips.pop()
        for up in self.ups: x = up(x, skips.pop())
        return self.outc(x)
''')

add_md("## 6. Losses & Metrics")
add_code('''class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    def forward(self, logits, targets):
        probs, targets = torch.sigmoid(logits).view(-1), targets.view(-1)
        return 1.0 - (2.0 * (probs * targets).sum() + self.smooth) / (probs.sum() + targets.sum() + self.smooth)

class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=None):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]) if pos_weight else None)
        self.dice = DiceLoss()
    def forward(self, l, t): return 0.5 * self.bce(l, t) + 0.5 * self.dice(l, t)

def dice_coeff(logits, targets):
    with torch.no_grad():
        preds, targets = (torch.sigmoid(logits)>0.5).float().view(-1), targets.view(-1)
        return ((2.0 * (preds * targets).sum() + 1e-6) / (preds.sum() + targets.sum() + 1e-6)).item()
''')

add_md("## 7. Stage 1 Training (Liver)")
add_code('''def train_stage1():
    train_idx, val_idx = get_splits(Config.csv_path)
    train_loader = DataLoader(LiTSDataset(Config.csv_path, "liver", True, train_idx), Config.s1_batch_size, shuffle=True)
    val_loader = DataLoader(LiTSDataset(Config.csv_path, "liver", False, val_idx), Config.s1_batch_size, shuffle=False)
    
    model = UNet().to(Config.device)
    crit = BCEDiceLoss(Config.s1_pos_weight)
    opt = optim.AdamW(model.parameters(), lr=Config.s1_lr, weight_decay=1e-5)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=Config.s1_lr, steps_per_epoch=len(train_loader), epochs=Config.s1_epochs)
    
    best_dice = 0.0
    for epoch in range(Config.s1_epochs):
        model.train()
        t_loss, t_dice = 0, 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1} Train", leave=False):
            x, y = x.to(Config.device), y.to(Config.device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            sched.step()
            t_loss += loss.item() * x.size(0)
            t_dice += dice_coeff(logits, y) * x.size(0)
            
        model.eval()
        v_loss, v_dice = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(Config.device), y.to(Config.device)
                logits = model(x)
                v_loss += crit(logits, y).item() * x.size(0)
                v_dice += dice_coeff(logits, y) * x.size(0)
                
        n_t, n_v = len(train_loader.dataset), len(val_loader.dataset)
        print(f"Epoch {epoch+1} | Train Loss: {t_loss/n_t:.4f} Dice: {t_dice/n_t:.4f} | Val Loss: {v_loss/n_v:.4f} Dice: {v_dice/n_v:.4f}")
        
        if (v_dice/n_v) > best_dice:
            best_dice = v_dice/n_v
            torch.save(model.state_dict(), f"{Config.checkpoints_dir}/stage1_best.pth")

# Uncomment to run:
# train_stage1()
''')

add_md("## 8. Stage 2 Training (Tumour)")
add_code('''def train_stage2():
    train_idx, val_idx = get_splits(Config.csv_path)
    train_loader = DataLoader(LiTSDataset(Config.csv_path, "tumour", True, train_idx, target_size=Config.s2_target_size), Config.s2_batch_size, shuffle=True)
    val_loader = DataLoader(LiTSDataset(Config.csv_path, "tumour", False, val_idx, target_size=Config.s2_target_size), Config.s2_batch_size, shuffle=False)
    
    model = UNet().to(Config.device)
    crit = BCEDiceLoss(Config.s2_pos_weight)
    opt = optim.AdamW(model.parameters(), lr=Config.s2_lr, weight_decay=1e-5)
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=Config.s2_lr, steps_per_epoch=len(train_loader), epochs=Config.s2_epochs)
    
    best_dice = 0.0
    for epoch in range(Config.s2_epochs):
        model.train()
        t_loss, t_dice = 0, 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1} Train", leave=False):
            x, y = x.to(Config.device), y.to(Config.device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            sched.step()
            t_loss += loss.item() * x.size(0)
            t_dice += dice_coeff(logits, y) * x.size(0)
            
        model.eval()
        v_loss, v_dice = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(Config.device), y.to(Config.device)
                logits = model(x)
                v_loss += crit(logits, y).item() * x.size(0)
                v_dice += dice_coeff(logits, y) * x.size(0)
                
        n_t, n_v = len(train_loader.dataset), len(val_loader.dataset)
        print(f"Epoch {epoch+1} | Train Loss: {t_loss/n_t:.4f} Dice: {t_dice/n_t:.4f} | Val Loss: {v_loss/n_v:.4f} Dice: {v_dice/n_v:.4f}")
        
        if (v_dice/n_v) > best_dice:
            best_dice = v_dice/n_v
            torch.save(model.state_dict(), f"{Config.checkpoints_dir}/stage2_best.pth")

# Uncomment to run:
# train_stage2()
''')

add_md("## 9. Full Inference & Evaluation")
add_code('''# The remaining inference, bounding box mapping, and evaluate.py logic goes here
print("Run python inference.py and evaluate.py via terminal for full dataset reporting.")
''')

add_md("## 10. Generate Clinical Report Card")
add_code('''# Run python visualise.py to generate PNG reports
print("Run python visualise.py via terminal for the visual reports.")
''')

with open("/home/kali/Documents/DLMI/lits_project/pipeline_v2.ipynb", "w") as f:
    json.dump(notebook, f, indent=1)
