import timm
import segmentation_models_pytorch as smp
from monai.networks.nets import SwinUNETR
from src import config
from src.rt_detr_decoder import RTDETRSegmenter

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
        print("[*] Budowanie hybrydowego enkodera RT-DETR-L (ResNet Feature Extractor)...")
        # Wykorzystujemy ultra-stabilny i dostępny w każdej wersji timm model resnet50.
        # W trybie features_only=True wyciągamy dokładnie wieloskalowe cechy P3, P4, P5.
        rtdetr_backbone = timm.create_model(
            'resnet50',  
            pretrained=True, 
            features_only=True,
            out_indices=(2, 3, 4) # indeksy odpowiadające mapom cech P3, P4, P5
        )
        
        # Pobranie docelowego rozmiaru z konfiguracji eksperymentu
        target_size = tuple(config.IMAGE_SIZE) if hasattr(config, 'IMAGE_SIZE') else (256, 256)
        
        # Zwracamy spięty model (rdzeń + nasz dekoder segmentacyjny)
        return RTDETRSegmenter(
            backbone_model=rtdetr_backbone,
            num_classes=config.NUM_CLASSES,
            target_size=target_size
        )
    
    else:
        raise ValueError(f"Nieznany model: {model_name}. Dostępne opcje to: 'unet', 'unet++', 'swin', 'rt-detr'.")