import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        Computes the Dice Loss.
        Args:
            logits (Tensor): Model predictions (raw logits), shape (N, 1, H, W).
            targets (Tensor): Ground truth, shape (N, 1, H, W).
        Returns:
            Tensor: Dice loss value.
        """
        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(logits)
        
        # Flatten tensors
        probs = probs.view(-1)
        targets = targets.view(-1)
        
        # Calculate intersection and union
        intersection = (probs * targets).sum()
        union = probs.sum() + targets.sum()
        
        # Calculate Dice score
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        
        # Return 1 - Dice as loss
        return 1. - dice

class CombinedLoss(nn.Module):
    def __init__(self, pos_weight=None, dice_weight=0.5, bce_weight=0.5):
        """
        Combined Loss = dice_weight * DiceLoss + bce_weight * BCEWithLogitsLoss
        Args:
            pos_weight (Tensor or float): Weight for the positive class to handle imbalance.
            dice_weight (float): Weight for the Dice loss component.
            bce_weight (float): Weight for the BCE loss component.
        """
        super(CombinedLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        
        if pos_weight is not None:
            if not isinstance(pos_weight, torch.Tensor):
                pos_weight = torch.tensor([pos_weight])
            self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            self.bce = nn.BCEWithLogitsLoss()
            
        self.dice = DiceLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss

def dice_coeff(logits, targets, threshold=0.5, smooth=1e-6):
    """
    Computes the Dice coefficient metric.
    Args:
        logits (Tensor): Model predictions (raw logits), shape (N, 1, H, W).
        targets (Tensor): Ground truth, shape (N, 1, H, W).
        threshold (float): Threshold to binarize probabilities.
        smooth (float): Smoothing factor to avoid division by zero.
    Returns:
        float: Dice coefficient.
    """
    with torch.no_grad():
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()
        
        preds = preds.view(-1)
        targets = targets.view(-1)
        
        intersection = (preds * targets).sum()
        union = preds.sum() + targets.sum()
        
        dice = (2. * intersection + smooth) / (union + smooth)
        return dice.item()

# Example usage/test
if __name__ == '__main__':
    logits = torch.randn(2, 1, 512, 512)
    targets = torch.randint(0, 2, (2, 1, 512, 512)).float()
    
    # Test Dice Loss
    dice_loss_fn = DiceLoss()
    d_loss = dice_loss_fn(logits, targets)
    print(f"Dice Loss: {d_loss.item():.4f}")
    
    # Test Combined Loss with pos_weight
    combined_loss_fn = CombinedLoss(pos_weight=10.0)
    c_loss = combined_loss_fn(logits, targets)
    print(f"Combined Loss: {c_loss.item():.4f}")
    
    # Test Dice Coefficient
    d_coeff = dice_coeff(logits, targets)
    print(f"Dice Coefficient: {d_coeff:.4f}")
