import segmentation_models_pytorch as smp
from monai.networks.nets import SwinUNETR
from src import config

def get_unet():
    model = smp.Unet(
        encoder_name="resnet34",        
        encoder_weights="imagenet",     
        in_channels=config.IN_CHANNELS,                  
        classes=config.NUM_CLASSES,
        decoder_dropout=0.2, 
    )
    return model

def get_unet_plus_plus():
    model = smp.UnetPlusPlus(
        encoder_name="resnet34",        
        encoder_weights="imagenet",     
        in_channels=config.IN_CHANNELS,                  
        classes=config.NUM_CLASSES,
        decoder_dropout=0.2,
    )
    return model

def get_swin_unetr():
    model = SwinUNETR(
        in_channels=config.IN_CHANNELS,
        out_channels=config.NUM_CLASSES,
        feature_size=24,
        spatial_dims=2,
        use_checkpoint=True  
    )
    return model

def get_model(model_name):
    model_name = model_name.lower()
    if model_name == 'unet':
        return get_unet()
    elif model_name == 'unet++':  
        return get_unet_plus_plus()
    elif model_name == 'swin':
        return get_swin_unetr()
    else:
        raise ValueError(f"Unknown model: {model_name}. Select 'unet', 'unet++' or 'swin'.")