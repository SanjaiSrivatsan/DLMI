import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Conv2d -> BatchNorm2d -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with MaxPool2d then DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then DoubleConv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Bilinear upsampling + 1x1 conv to reduce channels
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        # x1 is from the previous layer, x2 is the skip connection
        x1 = self.up(x1)
        
        # Padding in case the dimensions don't match perfectly
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        if diffY > 0 or diffX > 0:
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2])
            
        # Concatenate along the channel dimension
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    """Final 1x1 convolution"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    2D U-Net for Medical Image Segmentation
    """
    def __init__(self, n_channels=1, n_classes=1, depth=4, base_channels=64):
        """
        Args:
            n_channels (int): Number of input channels (e.g., 1 for grayscale CT).
            n_classes (int): Number of output classes.
            depth (int): Number of downsampling levels (default: 4).
            base_channels (int): Number of filters in the first conv layer.
        """
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.depth = depth

        self.inc = DoubleConv(n_channels, base_channels)
        
        # Build down paths
        self.downs = nn.ModuleList()
        in_c = base_channels
        for _ in range(depth - 1):
            out_c = in_c * 2
            self.downs.append(Down(in_c, out_c))
            in_c = out_c
            
        # The bottom-most layer has the same channels if we were to upsample by half immediately,
        # but typical U-Net doubles channels at the bottom too.
        out_c = in_c * 2
        self.downs.append(Down(in_c, out_c))
        in_c = out_c
        
        # Build up paths
        self.ups = nn.ModuleList()
        for _ in range(depth):
            out_c = in_c // 2
            self.ups.append(Up(in_c, out_c))
            in_c = out_c
            
        self.outc = OutConv(base_channels, n_classes)

    def forward(self, x):
        features = []
        x = self.inc(x)
        features.append(x)
        
        # Down sample and store features for skip connections
        for i in range(self.depth):
            x = self.downs[i](x)
            if i < self.depth - 1:
                features.append(x)
                
        # Up sample and concatenate
        for i in range(self.depth):
            skip_idx = -(i + 1)
            x = self.ups[i](x, features[skip_idx])
            
        logits = self.outc(x)
        return logits

# Example usage/test
if __name__ == '__main__':
    model = UNet(n_channels=1, n_classes=1, depth=4)
    x = torch.randn(2, 1, 512, 512)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
