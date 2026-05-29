import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_train_transforms():
    return A.Compose([
        # 1. Zmiana rozmiaru do formatu wejściowego sieci [256, 256]
        A.Resize(256, 256),
        
        # 2. Podstawowe augmentacje geometryczne (odbicia lustrzane)
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        
        # 3. Bezpieczny i nowoczesny zamiennik ShiftScaleRotate (Wycisza UserWarning)
        A.Affine(
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)}, # Przesunięcie max 10% (shift_limit=0.1)
            scale=(0.9, 1.1),                                       # Skalowanie w zakresie 90%-110% (scale_limit=0.1)
            rotate=(-30, 30),                                       # Rotacja max 30 stopni (rotate_limit=30)
            p=0.5
        ),
        
        # 4. Losowe wycinanie otworów (imitacja odblasków światła i przeszkód na tkankach)
        A.CoarseDropout(
            num_holes_range=(1, 8), 
            hole_height_range=(1, 16), 
            hole_width_range=(1, 16), 
            p=0.2
        ),
        
        # 5. Normalizacja wagami ImageNet oraz konwersja na Tensor PyTorch
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])

def get_val_transforms():
    return A.Compose([
        # Dane walidacyjne/testowe przechodzą wyłącznie przez skalowanie i identyczną normalizację
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])