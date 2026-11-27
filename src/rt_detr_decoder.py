import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class RTDETRSegmentationHead(nn.Module):
    """
    Convolutional decoder over three ResNet feature maps.

    The class name is legacy. This head is not an RT-DETR transformer decoder
    and it does not use object queries.
    """
    def __init__(self, feature_channels, num_classes=1, target_size=(256, 256)):
        super().__init__()
        self.target_size = target_size
        
        c3, c4, c5 = feature_channels
        
        # Channels processing and unification blocks
        self.p5_conv = ConvBlock(c5, 128)
        self.p4_conv = ConvBlock(c4, 128)
        self.p3_conv = ConvBlock(c3, 128)
        
        # Final feature fusion (3 * 128 = 384)
        self.fusion = nn.Sequential(
            ConvBlock(384, 128),
            ConvBlock(128, 64),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def forward(self, features):
        f3, f4, f5 = features
        
        # Standardize the number of channels
        p5 = self.p5_conv(f5)
        p4 = self.p4_conv(f4)
        p3 = self.p3_conv(f3)
        
        size_target = f3.shape[2:]
        p5_up = F.interpolate(p5, size=size_target, mode='bilinear', align_corners=False)
        p4_up = F.interpolate(p4, size=size_target, mode='bilinear', align_corners=False)
        
        x = torch.cat([p3, p4_up, p5_up], dim=1)
        
        logits = self.fusion(x)
        return F.interpolate(logits, size=self.target_size, mode='bilinear', align_corners=False)

class RTDETRSegmenter(nn.Module):
    def __init__(self, backbone_model, num_classes=1, target_size=(256, 256)):
        super().__init__()
        self.backbone = backbone_model
        
        feature_channels = [info['num_chs'] for info in backbone_model.feature_info[-3:]]
        
        self.head = RTDETRSegmentationHead(
            feature_channels=feature_channels,
            num_classes=num_classes,
            target_size=target_size
        )

    def forward(self, x):
        features = self.backbone(x)
        return self.head(features[-3:])