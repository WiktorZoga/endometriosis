import os
import torch
import random
import numpy as np

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def get_run_dir():
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return os.path.join("outputs", f"run_{timestamp}"), timestamp

def calculate_metrics(outputs, masks, threshold=0.5):
    """Oblicza Dice i IoU po zastosowaniu progu."""
    outputs = (torch.sigmoid(outputs) > threshold).float()
    masks = (masks > 0.5).float()
    
    intersection = (outputs * masks).sum()
    dice = (2. * intersection) / (outputs.sum() + masks.sum() + 1e-7)
    
    union = outputs.sum() + masks.sum() - intersection
    iou = intersection / (union + 1e-7)
    
    return dice, iou