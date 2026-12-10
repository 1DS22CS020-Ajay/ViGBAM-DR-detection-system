"""
model_architecture.py

VGG16-CBAM Model Architecture Definition
This file contains ONLY the model architecture (no training code)
Can be imported by other scripts to load trained weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ============================================================================
# CBAM (Convolutional Block Attention Module) Implementation
# ============================================================================

class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = self.sigmoid(avg_out + max_out)
        return out


class SpatialAttention(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(x_cat))
        return out


class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# ============================================================================
# VGG16 with CBAM Attention
# ============================================================================

class VGG19_CBAM(nn.Module):
    """
    VGG19 model with CBAM attention modules integrated
    """
    def __init__(self, num_classes=5, pretrained=True, freeze_features=True):
        super(VGG19_CBAM, self).__init__()

        # Load pretrained VGG19
        vgg19 = models.vgg19(pretrained=pretrained)

        # Extract feature layers
        self.features = vgg19.features

        # Freeze feature extraction layers if specified
        if freeze_features:
            for param in self.features.parameters():
                param.requires_grad = False

        # CBAM modules (same channel sizes as VGG16)
        self.cbam1 = CBAM(256, reduction_ratio=16)
        self.cbam2 = CBAM(512, reduction_ratio=16)
        self.cbam3 = CBAM(512, reduction_ratio=16)

        # Adaptive pooling
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(4096, 1024),
            nn.ReLU(True),
            nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        # Block 1 & 2
        for i in range(10):
            x = self.features[i](x)

        # Block 3 + CBAM
        for i in range(10, 19):   # VGG19 block3 is deeper
            x = self.features[i](x)
        x = self.cbam1(x)

        # Block 4 + CBAM
        for i in range(19, 28):
            x = self.features[i](x)
        x = self.cbam2(x)

        # Block 5 + CBAM
        for i in range(28, len(self.features)):
            x = self.features[i](x)
        x = self.cbam3(x)

        # Pooling
        x = self.avgpool(x)

        # Flatten
        x = torch.flatten(x, 1)

        # Classifier
        x = self.classifier(x)

        return x

    def _initialize_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


# ============================================================================
# Helper function to load trained model
# ============================================================================

def load_trained_model(weights_path, num_classes=5, device='cpu'):
    """
    Load a trained VGG16_CBAM model from saved weights
    
    Args:
        weights_path: Path to the .pth weights file
        num_classes: Number of output classes (default: 5)
        device: Device to load the model on
    
    Returns:
        model: Loaded model in eval mode
    """
    # Create model architecture
    model = VGG19_CBAM(num_classes=num_classes, pretrained=False, freeze_features=False)
    
    # Load weights
    checkpoint = torch.load(weights_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        if 'best_kappa' in checkpoint:
            print(f"Best kappa: {checkpoint['best_kappa']:.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing VGG19_CBAM model architecture...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = VGG19_CBAM(num_classes=5, pretrained=False, freeze_features=True)
    model = model.to(device)
    
    # Test with dummy input
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of classes: {output.shape[1]}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("\n✓ Model architecture is working correctly!")