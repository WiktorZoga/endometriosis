import os
import sys
import cv2
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import config
from src.utils import get_device, set_seed
from src.models import get_model
from src.transforms import get_val_transforms

def predict_single_image(image_path, model_name, weights_path, output_path=None):
    device = get_device()
    set_seed(config.SEED)
    model_name = model_name.lower().strip()
    
    print(f"[*] Inference on a single laparoscopic image ({device})")
    
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"[!] Specified model weights file not found: {weights_path}")
        
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"[!] Input image file does not exist: {image_path}")

    print(f"[*] Analyzing weights file structure: {os.path.basename(weights_path)}")
    state_dict = torch.load(weights_path, map_location='cpu')
    first_key = list(state_dict.keys())[0] if state_dict.keys() else ""
    
    if first_key.startswith("models."):
        print("    -> [Ensemble Detected] Initializing unified ensemble model class (5-Fold)...")
        from src.models import SegmentationEnsemble
        model = SegmentationEnsemble(model_name=model_name, num_folds=5).to(device)
    else:
        print("    -> Initializing standard single model architecture...")
        model = get_model(model_name).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    print(f"[*] Loading input image: {image_path}")
    image = cv2.imread(image_path)
    original_size = image.shape[:2] # [height, width] to restore mask scale
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    transforms = get_val_transforms()
    augmented = transforms(image=image_rgb)
    tensor_image = augmented['image'].unsqueeze(0).to(device) # Batch dimension [1, 3, 256, 256]

    print("[*] Processing image through neural network...")
    with torch.no_grad():
        output = model(tensor_image)
        # Threshold limit taken directly from project global constants
        pred_mask = (torch.sigmoid(output) > config.THRESHOLD).float().cpu().squeeze().numpy()

    # Restore original frame resolution
    pred_mask_resized = cv2.resize(pred_mask, (original_size[1], original_size[0]), interpolation=cv2.INTER_NEAREST)

    # 6. Save binary PNG mask or generate a comparison plot for review
    if output_path:
        mask_to_save = (pred_mask_resized * 255).astype(np.uint8)
        cv2.imwrite(output_path, mask_to_save)
        print(f"[======= SUCCESS =======]\n[+] Output binary mask successfully saved to: {output_path}")
    else:
        print("[+] Generating graphical inference comparison...")
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        
        # Display source image
        axes[0].imshow(image_rgb)
        axes[0].set_title("Original Laparoscopic Image")
        axes[0].axis("off")
        
        # Overlay semi-transparent mask on image to demonstrate tissue localization
        axes[1].imshow(image_rgb)
        axes[1].imshow(pred_mask_resized, cmap='jet', alpha=0.45)
        axes[1].set_title(f"Model Detection and Segmentation ({model_name.upper()})")
        axes[1].axis("off")
        
        plt.tight_layout()
        print("[======= SUCCESS =======]\n[+] Displaying prediction preview.")
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Production inference script for a single laparoscopic image")
    parser.add_argument("--image", type=str, required=True, help="Path to input .jpg image")
    parser.add_argument("--weights", type=str, required=True, help="Path to selected .pth weights file (specific fold or unified ensemble)")
    parser.add_argument("--model", type=str, default='unet', help="Network architecture (unet, unet++, swin, rt-detr)")
    parser.add_argument("--output", type=str, default=None, help="Optional save path for output binary mask (.png)")
    args = parser.parse_args()

    predict_single_image(
        image_path=args.image, 
        model_name=args.model, 
        weights_path=args.weights, 
        output_path=args.output
    )