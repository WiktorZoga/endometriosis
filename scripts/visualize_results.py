import os
import sys
import glob
import torch
import json
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import config
from src.config_loader import load_config
from src.models import get_model
from src.utils import get_device
from src.visualization import plot_learning_curves, generate_split_outputs

def run_visualization(run_dir, model_name, target_fold):
    device = get_device()
    
    # Resolving weights: check for single model or specified fold
    single_model_path = os.path.join(run_dir, f"best_{model_name}.pth")
    fold_model_path = os.path.join(run_dir, f"best_{model_name}_fold_{target_fold}.pth")
    
    if os.path.exists(single_model_path):
        save_path = single_model_path
    elif os.path.exists(fold_model_path):
        save_path = fold_model_path
        print(f"[*] K-Fold run detected. Generating visualizations using Fold {target_fold}.")
    else:
        print(f"[-] ERROR: Weights not found in {run_dir}. Did you specify the correct fold?")
        return

    model = get_model(model_name).to(device)
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    # Generate results
    print(f"[*] Generating overlay for test images using {os.path.basename(save_path)}...")
    test_images = glob.glob(os.path.join(config.DATA_DIR, "test", "*.jpg"))
    test_results_path = os.path.join(run_dir, "test_results")
    generate_split_outputs(
        model, 
        device, 
        test_images, 
        test_results_path,
        max_images=None
    )
    print(f"[+] Generated overlay images in {test_results_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize model results and curves")
    parser.add_argument("--run_dir", type=str, required=True, help="Path to the training run directory")
    parser.add_argument("--config", type=str, default="default.yaml", help="name of config file in ./configs/")
    parser.add_argument("--model", type=str, default=None, help="Model name (unet, unet++, swin)")
    parser.add_argument("--fold", type=int, default=1, help="Which fold to use for visualization if K-Fold (default: 1)")
    args = parser.parse_args()

    updates = {
        "model": ("model", "name"),
    }

    cfg = load_config(f"{config.ROOT_DIR}/configs/{args.config}")

    for arg_name, (section, key) in updates.items():
        val = getattr(args, arg_name)
        if val is not None:
            cfg[section][key] = val

    
    run_visualization(args.run_dir, cfg['model']['name'], args.fold)