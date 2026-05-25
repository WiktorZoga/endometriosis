import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

class GlendaDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # 1. Sprawdź czy plik istnieje, jeśli nie - rzuć błąd z info
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"File not found: {img_path}")

        img_dir = os.path.dirname(img_path)
        img_name = os.path.basename(img_path)
        
        # 2. Obsługa rozszerzeń dla masek
        name_no_ext = os.path.splitext(img_name)[0]
        mask_name = f"mask_{name_no_ext}.png"
        mask_path = os.path.join(img_dir, mask_name)

        # Wczytanie obrazu
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 3. Wczytanie maski
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask > 0).astype(np.float32)
        else:
            # Jeśli brak maski, stwórz pustą (ważne przy zbiorach typu test)
            mask = np.zeros(image.shape[:2], dtype=np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.float32)

        if mask.ndim == 2:
            mask = mask.unsqueeze(0) # Dodajemy wymiar kanału [1, H, W]
        elif mask.ndim == 3 and mask.shape[0] != 1:
            mask = mask[0:1, ...] 

        return image, mask
    


