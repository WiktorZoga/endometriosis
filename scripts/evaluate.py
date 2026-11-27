import os
import sys
import glob
import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import config
from src.config_loader import load_config
from src.transforms import get_val_transforms
from src.dataset import GlendaDataset
from src.models import get_model
from src.engine import evaluate
from src.utils import get_device
from src.losses import get_criterion

def main():
    parser = argparse.ArgumentParser(description="Model evaluation on test dataset")
    parser.add_argument("--config", type=str, default="default.yaml", help="Name of configuration file at ./configs/")
    parser.add_argument("--mode", type=str, choices=["folds", "single"], required=True, help="Folds or single .pth")
    parser.add_argument("--run_dir", type=str, default=None, help="Run directory cross validation weights: best_*_fold_*.pth")
    parser.add_argument("--weights_path", type=str, default=None, help="Path to single .pth")
    parser.add_argument("--model", type=str, default=None, help="Model name")
    args = parser.parse_args()

    if args.mode == "folds" and not args.run_dir:
        parser.error("[!] '--mode folds' requires the '--run_dir' parameter.")
    if args.mode == "single" and not args.weights_path:
        parser.error("[!] '--mode single' requires a direct path to the weights file via '--weights_path'.")

    cfg = load_config(f"{config.ROOT_DIR}/configs/{args.config}")
    if args.model:
        cfg['model']['name'] = args.model

    device = get_device()
    print(f"[*] Evaluation mode: {args.mode.upper()} | Device: {device}")

    test_files = glob.glob(os.path.join(config.DATA_DIR, "test", "*.jpg"))
    if not test_files:
        raise FileNotFoundError(f"[!] No images found in test directory: {config.DATA_DIR}/test")
        
    test_dataset = GlendaDataset(test_files, transform=get_val_transforms())
    test_loader = DataLoader(test_dataset, batch_size=cfg['training']['batch_size'], shuffle=False)
    print(f"[+] Loaded {len(test_files)} test samples.")

    criterion = get_criterion(cfg['training']['criterion']) 
    model_name = cfg['model']['name'].lower().strip()

    weights_to_test = []
    if args.mode == "folds":
        weights_to_test = sorted(glob.glob(os.path.join(args.run_dir, f"best_{model_name}_fold_*.pth")))
        if not weights_to_test:
            raise FileNotFoundError(f"[!] No weights files found for model '{model_name}' in directory: {args.run_dir}")
        print(f"[+] Found {len(weights_to_test)} folds in directory for sequential evaluation.")
    else:
        if not os.path.exists(args.weights_path):
            raise FileNotFoundError(f"[!] The specified weights file does not exist: {args.weights_path}")
        weights_to_test = [args.weights_path]

    dice_scores = []
    iou_scores = []

    with torch.no_grad():
        for weight_path in weights_to_test:
            print(f"\n[*] Running evaluation for weights: {os.path.basename(weight_path)}")
            
            state_dict = torch.load(weight_path, map_location='cpu')
            first_key = list(state_dict.keys())[0] if state_dict.keys() else ""
            
            if first_key.startswith("models."):
                print("    -> [Ensemble Detected] Building model ensemble structure...")
                from src.models import SegmentationEnsemble
                fold_indices = [
                    int(key.split(".")[1])
                    for key in state_dict
                    if key.startswith("models.") and key.split(".")[1].isdigit()
                ]
                num_folds = max(fold_indices) + 1 if fold_indices else 5
                model = SegmentationEnsemble(model_name=cfg['model']['name'], num_folds=num_folds).to(device)
            else:
                model = get_model(cfg['model']['name']).to(device)

            model.load_state_dict(state_dict)
            model.eval()

            test_loss, test_dice, test_iou = evaluate(model, test_loader, criterion, device)
            
            if hasattr(test_dice, 'item'): test_dice = test_dice.item()
            if hasattr(test_iou, 'item'): test_iou = test_iou.item()
            
            dice_scores.append(test_dice)
            iou_scores.append(test_iou)
            print(f"    -> Results: Loss = {test_loss:.4f} | Dice = {test_dice:.4f} | IoU = {test_iou:.4f}")

    print("\n" + "="*50)
    print(" TEST DATASET METRICS SUMMARY")
    print("="*50)
    print(f"Model: {model_name.upper()}")
    if args.mode == "folds":
        print(f"Mean Dice (from {len(dice_scores)} folds):  {np.mean(dice_scores):.4f} ± {np.std(dice_scores):.4f}")
        print(f"Mean IoU:          {np.mean(iou_scores):.4f} ± {np.std(iou_scores):.4f}")
    else:
        print(f"Evaluated file:           {os.path.basename(args.weights_path)}")
        print(f"Final Dice Score:         {dice_scores[0]:.4f}")
        print(f"Final IoU:        {iou_scores[0]:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()