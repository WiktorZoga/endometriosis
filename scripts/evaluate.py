import os
import sys
import glob
import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import config
from src.transforms import get_val_transforms
from src.dataset import GlendaDataset
from src.models import get_model
from src.engine import evaluate
from src.utils import get_device
from src.losses import get_criterion

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model or K-Fold ensemble")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to the training run directory")
    parser.add_argument("--model", type=str, default="unet", help="Model architecture (unet/swin)")
    args = parser.parse_args()

    device = get_device()
    print(f"[*] Running evaluation on: {device}")

    # Data loading (Zbiór testowy jest ZAWSZE ten sam, co chroni naszą ewaluację)

    test_images = glob.glob(os.path.join(config.DATA_DIR, "test", "*.jpg"))

    test_ds = GlendaDataset(
        test_images, 
        transform=get_val_transforms()
    )
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)
    print(f"[*] Loaded {len(test_ds)} test images.")

    # Smart model resolution (Single vs K-Fold)
    single_model_path = os.path.join(args.run_dir, f"best_{args.model}.pth")
    fold_models = sorted(glob.glob(os.path.join(args.run_dir, f"best_{args.model}_fold_*.pth")))

    if os.path.exists(single_model_path):
        weights_list = [single_model_path]
        print("[*] Single model run detected.")
    elif fold_models:
        weights_list = fold_models
        print(f"[*] K-Fold ensemble detected ({len(weights_list)} folds).")
    else:
        print(f"[-] ERROR: No weights found in {args.run_dir}")
        return

    criterion = get_criterion(name='dice') # Ewaluujemy czystym Dicem dla przejrzystości
    
    dice_scores = []
    iou_scores = []

    print("[*] Testing model(s)...")
    for weight_path in weights_list:
        print(f"\n[*] Evaluating weights: {os.path.basename(weight_path)}")
        model = get_model(args.model).to(device)
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.eval()

        test_loss, test_dice, test_iou = evaluate(model, test_loader, criterion, device)
        dice_scores.append(test_dice)
        iou_scores.append(test_iou)
        
        print(f"    -> Loss: {test_loss:.4f} | Dice: {test_dice:.4f} | IoU: {test_iou:.4f}")

    # Statystyki końcowe
    print("\n" + "="*50)
    print("FINAL RESULTS ON TEST DATASET 🏆")
    print("="*50)
    print(f"Run Directory: {args.run_dir}")
    print(f"Model: {args.model.upper()}")
    
    if len(weights_list) > 1:
        print(f"Average Test Dice: {np.mean(dice_scores):.4f} ± {np.std(dice_scores):.4f}")
        print(f"Average Test IoU:  {np.mean(iou_scores):.4f} ± {np.std(iou_scores):.4f}")
    else:
        print(f"Test Dice Score: {dice_scores[0]:.4f}")
        print(f"Test IoU Score:  {iou_scores[0]:.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()