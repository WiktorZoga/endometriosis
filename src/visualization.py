import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from src import config
from src.transforms import get_val_transforms

def apply_mask_overlay(image, mask, color, alpha=0.7):
    overlay = image.copy()
    mask_indices = mask > 0
    overlay[mask_indices] = (1 - alpha) * overlay[mask_indices] + alpha * np.array(color)
    return overlay

def generate_split_outputs(model, device, image_paths, output_dir, max_images=None):
    """
    Przyjmuje listę ścieżek do obrazków, generuje predykcję i zapisuje siatkę 4 zdjęć.
    Original | GT (Doctor) | Prediction | Mask on image
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if max_images is not None:
        image_paths = image_paths[:max_images]
    
    transform = get_val_transforms()

    print(f"[*] Generating results for {len(image_paths)} images -> {output_dir}")
    
    for img_path in tqdm(image_paths, desc="Processing images", leave=False):
        img_dir = os.path.dirname(img_path)
        img_name = os.path.basename(img_path)
        
        # 1. Bezpieczne ładowanie nazw masek
        safe_name = img_name.replace(".jpg", ".png").replace(".JPG", ".png")
        mask_path = os.path.join(img_dir, f"mask_{safe_name}")
        
        image = cv2.imread(img_path)
        if image is None:
            continue
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        transformed = transform(image=image_rgb)
        tensor_image = transformed["image"].unsqueeze(0).to(device)
        
        # 2. Użycie globalnego THRESHOLD z configu
        with torch.no_grad():
            output = model(tensor_image)
            pred_mask = (torch.sigmoid(output) > config.THRESHOLD).float().cpu().squeeze().numpy()
            
        # 3. Naprawa wymiarów dla OpenCV: config to (H, W), cv2 wymaga (W, H)
        cv2_size = (config.IMAGE_SIZE[1], config.IMAGE_SIZE[0])
        img_show = cv2.resize(image_rgb, cv2_size)
        img_overlay = img_show.copy()
        
        has_gt = os.path.exists(mask_path)
        
        if has_gt:
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            true_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            true_mask = cv2.resize(true_mask, cv2_size)
            
            color_gt_mask = np.zeros_like(img_overlay)
            color_gt_mask[true_mask == 255] = [0, 255, 0] # ZIELONY dla Lekarza
            img_overlay = cv2.addWeighted(img_overlay, 1.0, color_gt_mask, 0.7, 0)

            pred_mask_uint8 = (pred_mask * 255).astype(np.uint8)
            color_pred_mask = np.zeros_like(img_overlay)
            color_pred_mask[pred_mask_uint8 == 255] = [0, 0, 255] # NIEBIESKI dla Modelu
            img_overlay = cv2.addWeighted(img_overlay, 1.0, color_pred_mask, 0.7, 0)
            
            axes[0].imshow(img_show)
            axes[0].set_title("Original")
            axes[1].imshow(true_mask, cmap='gray')
            axes[1].set_title("Ground Truth (Doctor)")
            axes[2].imshow(pred_mask, cmap='gray')
            axes[2].set_title("Model prediction")
            axes[3].imshow(img_overlay)
            axes[3].set_title("Masks (GT=Green, Model=Blue)")

        else:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            pred_mask_uint8 = (pred_mask * 255).astype(np.uint8)
            color_pred_mask = np.zeros_like(img_overlay)
            color_pred_mask[pred_mask_uint8 == 255] = [0, 0, 255] # NIEBIESKI
            img_overlay = cv2.addWeighted(img_overlay, 1.0, color_pred_mask, 0.7, 0)
            
            axes[0].imshow(img_show)
            axes[0].set_title("Original (no GT)")
            axes[1].imshow(pred_mask, cmap='gray')
            axes[1].set_title("Model prediction")
            axes[2].imshow(img_overlay)
            axes[2].set_title("Model masks (blue)")
            
        for ax in axes:
            ax.axis('off')
            
        save_path = os.path.join(output_dir, f"res_overlay_{img_name}")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig) 

def plot_learning_curves(history, save_path=None):
    """Plot Loss, Dice and IoU."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(epochs, history["train_loss"], 'b-', label='Train Loss')
    axes[0].plot(epochs, history["val_loss"], 'r-', label='Val Loss')
    axes[0].set_title('Loss History')
    axes[0].set_xlabel('Epochs')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.7)

    axes[1].plot(epochs, history["val_dice"], 'g-', label='Val Dice')
    axes[1].plot(epochs, history["val_iou"], 'm-', label='Val IoU')
    axes[1].set_title('Metrics History')
    axes[1].set_xlabel('Epochs')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.7)

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)