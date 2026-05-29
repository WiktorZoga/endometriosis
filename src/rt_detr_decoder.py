import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """Pomocniczy blok konwolucyjny z BatchNorm i aktywacją ReLU."""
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
    Dekoder łączący wielopoziomowe mapy cech z RT-DETR (Transformer Encoder)
    i mapujący je bezpośrednio do binarnej maski segmentacyjnej.
    """
    def __init__(self, feature_channels, num_classes=1, target_size=(256, 256)):
        super().__init__()
        self.target_size = target_size
        
        # Zakładamy, że feature_channels zawiera kanały z poziomów [P3, P4, P5] enkodera RT-DETR
        # Na przykład dla rt_detr_l z timm: [256, 256, 256] lub [384, 384, 384]
        c3, c4, c5 = feature_channels
        
        # Bloki przetwarzania i unifikacji kanałów
        self.p5_conv = ConvBlock(c5, 128)
        self.p4_conv = ConvBlock(c4, 128)
        self.p3_conv = ConvBlock(c3, 128)
        
        # Ostateczna fuzja cech (3 * 128 = 384)
        self.fusion = nn.Sequential(
            ConvBlock(384, 128),
            ConvBlock(128, 64),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def forward(self, features):
        # timm dla rt-detr zwraca listę map cech (zazwyczaj 3 poziomy rozdzielczości)
        # Np. dla wejścia 256x256 cechy mają wymiary: 32x32, 16x16, 8x8
        f3, f4, f5 = features
        
        # Standaryzacja liczby kanałów
        p5 = self.p5_conv(f5)
        p4 = self.p4_conv(f4)
        p3 = self.p3_conv(f3)
        
        # Upsampling wszystkich poziomów do rozdzielczości najwyższej mapy (f3 -> zazwyczaj 1/8 wejścia)
        size_target = f3.shape[2:]
        p5_up = F.interpolate(p5, size=size_target, mode='bilinear', align_corners=False)
        p4_up = F.interpolate(p4, size=size_target, mode='bilinear', align_corners=False)
        
        # Konkatenacja wieloskalowych reprezentacji przestrzennych
        x = torch.cat([p3, p4_up, p5_up], dim=1)
        
        # Fuzja i przywrócenie docelowego rozmiaru maski (np. 256x256)
        logits = self.fusion(x)
        return F.interpolate(logits, size=self.target_size, mode='bilinear', align_corners=False)

class RTDETRSegmenter(nn.Module):
    """Kompletny model spinający enkoder RT-DETR z dekoderem segmentacyjnym."""
    def __init__(self, backbone_model, num_classes=1, target_size=(256, 256)):
        super().__init__()
        self.backbone = backbone_model
        
        # Automatyczne pobranie liczby kanałów wyjściowych z enkodera timm
        feature_channels = [info['num_chs'] for info in backbone_model.feature_info[-3:]]
        
        self.head = RTDETRSegmentationHead(
            feature_channels=feature_channels,
            num_classes=num_classes,
            target_size=target_size
        )

    def forward(self, x):
        # Wyciągamy cechy wieloskalowe z hybrydowego enkodera RT-DETR
        features = self.backbone(x)
        # Bierzemy 3 ostatnie poziomy cech
        return self.head(features[-3:])
    