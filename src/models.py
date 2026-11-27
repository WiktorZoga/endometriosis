import timm
import segmentation_models_pytorch as smp
from monai.networks.nets import SwinUNETR
from src import config
from src.rt_detr_decoder import RTDETRSegmenter

import torch
import torch.nn as nn

class SegmentationEnsemble(nn.Module):
    def __init__(self, model_name, num_folds=5):
        super().__init__()
        self.models = nn.ModuleList([get_model(model_name) for _ in range(num_folds)])
        self.num_folds = num_folds

    def load_fold_weights(self, weights_paths):
        assert len(weights_paths) == self.num_folds, f"We need {self.num_folds} paths to weights."
        for i, path in enumerate(weights_paths):
            self.models[i].load_state_dict(torch.load(path, map_location='cpu'))
            print(f"[+] Loaded weights of Fold {i+1} from: {path}")

    def forward(self, x):
        ensemble_prob = None
        
        for model in self.models:
            logits = model(x)
            prob = torch.sigmoid(logits)
            
            if ensemble_prob is None:
                ensemble_prob = prob
            else:
                ensemble_prob += prob
                
        ensemble_prob /= self.num_folds
        
        eps = 1e-7
        ensemble_prob = torch.clamp(ensemble_prob, eps, 1.0 - eps)
        logits_out = torch.log(ensemble_prob / (1.0 - ensemble_prob))
        
        return logits_out

def get_model(model_name):
    model_name = model_name.lower().strip()
    
    if model_name == 'unet':
        return smp.Unet(
            encoder_name="resnet34", 
            encoder_weights="imagenet",
            in_channels=config.IN_CHANNELS,
            classes=config.NUM_CLASSES,
            decoder_dropout=0.2,
        )

    elif model_name == 'unet++':
        return smp.UnetPlusPlus(
            encoder_name="resnet34", 
            encoder_weights="imagenet",
            in_channels=config.IN_CHANNELS,
            classes=config.NUM_CLASSES,
            decoder_dropout=0.2,
        )

    elif model_name == 'swin':
        return SwinUNETR(
            in_channels=config.IN_CHANNELS,
            out_channels=config.NUM_CLASSES,
            feature_size=24,
            spatial_dims=2
        )
    
    elif model_name in ['rt-detr', 'rt_detr', 'rtdetr']:
        print("[*] Building ResNet-50 multi-scale segmenter (legacy config name: rt-detr).")
        rtdetr_backbone = timm.create_model(
            'resnet50',  
            pretrained=True, 
            features_only=True,
            out_indices=(2, 3, 4) 
        )
        
        target_size = tuple(config.IMAGE_SIZE) if hasattr(config, 'IMAGE_SIZE') else (256, 256)
        
        return RTDETRSegmenter(
            backbone_model=rtdetr_backbone,
            num_classes=config.NUM_CLASSES,
            target_size=target_size
        )
    
    else:
        raise ValueError(f"Unknown model: {model_name}. Available options are: 'unet', 'unet++', 'swin', 'rt-detr'.")