import os
import glob
import random
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import custom modules
from unet import UNet
from losses import CombinedLoss, dice_coeff
from lits_dataset import LiTSDataset

def main():
    # Configuration
    data_dir = '/home/kali/Documents/DLMI/data'
    epochs = 50
    batch_size = 16
    learning_rate = 1e-3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pos_weight = 10.0 # Approximate inverse class frequency for liver vs background
    
    # 1. Dataset Splitting (Case-Level to prevent leakage)
    all_volumes = sorted(glob.glob(os.path.join(data_dir, 'volumes', 'volume-*.nii*')))
    random.seed(42)
    random.shuffle(all_volumes)
    
    split_idx = int(0.8 * len(all_volumes))
    train_vols = all_volumes[:split_idx]
    val_vols = all_volumes[split_idx:]
    
    print(f"Total volumes: {len(all_volumes)}")
    print(f"Training on {len(train_vols)} volumes, Validating on {len(val_vols)} volumes")
    
    # Initialize Datasets
    print("Initializing Training Dataset...")
    train_dataset = LiTSDataset(data_dir, mode='liver', augment=True, vol_files=train_vols)
    print("Initializing Validation Dataset...")
    val_dataset = LiTSDataset(data_dir, mode='liver', augment=False, vol_files=val_vols)
    
    # Initialize DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 2. Model, Loss, Optimizer, Scheduler
    model = UNet(n_channels=1, n_classes=1, depth=4).to(device)
    criterion = CombinedLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, 
        steps_per_epoch=len(train_loader), epochs=epochs
    )
    
    # Tracking metrics
    history = {'train_loss': [], 'val_loss': [], 'train_dice': [], 'val_dice': []}
    best_val_dice = 0.0
    
    os.makedirs('checkpoints', exist_ok=True)
    
    # 3. Training Loop
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_dice_sum = 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for images, masks in train_pbar:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Metrics
            dice = dice_coeff(logits, masks)
            train_loss += loss.item() * images.size(0)
            train_dice_sum += dice * images.size(0)
            
            train_pbar.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{dice:.4f}"})
            
        epoch_train_loss = train_loss / len(train_dataset)
        epoch_train_dice = train_dice_sum / len(train_dataset)
        
        # Validation Loop
        model.eval()
        val_loss = 0.0
        val_dice_sum = 0.0
        
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
        with torch.no_grad():
            for images, masks in val_pbar:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                loss = criterion(logits, masks)
                
                dice = dice_coeff(logits, masks)
                val_loss += loss.item() * images.size(0)
                val_dice_sum += dice * images.size(0)
                
                val_pbar.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{dice:.4f}"})
                
        epoch_val_loss = val_loss / len(val_dataset)
        epoch_val_dice = val_dice_sum / len(val_dataset)
        
        print(f"Epoch {epoch+1} Summary: "
              f"Train Loss: {epoch_train_loss:.4f}, Train Dice: {epoch_train_dice:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}, Val Dice: {epoch_val_dice:.4f}")
        
        # Save History
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_dice'].append(epoch_train_dice)
        history['val_dice'].append(epoch_val_dice)
        
        # Save Best Model
        if epoch_val_dice > best_val_dice:
            best_val_dice = epoch_val_dice
            print(f"--> New best model found! Val Dice: {best_val_dice:.4f}. Saving...")
            torch.save(model.state_dict(), 'checkpoints/best_liver_unet.pth')

    # 4. Plotting Curves
    print("Training complete. Plotting curves...")
    plt.figure(figsize=(12, 5))
    
    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Dice Plot
    plt.subplot(1, 2, 2)
    plt.plot(history['train_dice'], label='Train Dice')
    plt.plot(history['val_dice'], label='Val Dice')
    plt.title('Dice Coefficient over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Dice Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    print("Saved training curves to 'training_curves.png'")

if __name__ == '__main__':
    main()
