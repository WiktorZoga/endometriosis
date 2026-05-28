import segmentation_models_pytorch as smp
from monai.networks.nets import SwinUNETR
from src import config

def get_model(model_name):
    model_name = model_name.lower()
    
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
    
    else:
        raise ValueError(f"Nieznany model: {model_name}. Dostępne: 'unet', 'unet++', 'swin'.")