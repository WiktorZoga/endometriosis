import albumentations as A
from albumentations.pytorch import ToTensorV2
from src import config

# src/transforms.py
def get_train_transforms():
    return A.Compose([
        A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), rotate=(-30, 30), p=0.5), 
        A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        A.RandomBrightnessContrast(p=0.2),
        A.CoarseDropout(num_holes_range=(1, 8), hole_height_range=(1, 16), hole_width_range=(1, 16), p=0.2),
        A.Normalize(mean=config.MEAN, std=config.STD),
        ToTensorV2(),
    ])

def get_val_transforms():
    """Transforms with augmentation without augmentation"""
    return A.Compose([
        A.Resize(config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]),
        A.Normalize(mean=config.MEAN, std=config.STD),
        ToTensorV2(),
    ])