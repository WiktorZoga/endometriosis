import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

class GlendaDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # 1. Zabezpieczenie przed błędną ścieżką
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Brak pliku: {img_path}")

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 2. Bezpieczne szukanie maski
        img_dir = os.path.dirname(img_path)
        img_name = os.path.basename(img_path)
        name_no_ext = os.path.splitext(img_name)[0]
        mask_path = os.path.join(img_dir, f"mask_{name_no_ext}.png")

        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask > 0).astype(np.float32)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented['image'], augmented['mask']
        
        # 3. Konwersja maski na tensor tutaj!
        if isinstance(mask, torch.Tensor):
            mask = mask.clone().detach().float()
        else:
            mask = torch.from_numpy(mask).float()
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
            
        return image, mask