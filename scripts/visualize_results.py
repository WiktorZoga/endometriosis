import os
import sys
import glob
import torch
import argparse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config_loader import load_config
from src import config
from src.models import get_model
from src.utils import get_device
from src.visualization import plot_learning_curves, generate_split_outputs

def main():
    parser = argparse.ArgumentParser(description="Visualize network results, generate mask overlays and learning curves")
    parser.add_argument("--config", type=str, default="default.yaml", help="Name of the configuration file in ./configs/")
    parser.add_argument("--mode", type=str, choices=["fold", "single"], required=True, help="Weights selection mode: 'fold' (specific fold from run_dir) or 'single' (exact .pth file)")
    parser.add_argument("--run_dir", type=str, default=None, help="Required for 'fold' mode and curves: path to the run directory (outputs/run_...)")
    parser.add_argument("--weights_path", type=str, default=None, help="Required for 'single' mode: direct path to a specific .pth weights file")
    parser.add_argument("--model", type=str, default=None, help="Override the model name from the config file")
    parser.add_argument("--fold", type=int, default=1, help="Used only in 'fold' mode: the fold number to visualize masks for (default: 1)")
    args = parser.parse_args()

    if args.mode == "fold" and not args.run_dir:
        parser.error("[!] In '--mode fold' you must provide the '--run_dir' parameter.")
    if args.mode == "single" and not args.weights_path:
        parser.error("[!] In '--mode single' you must provide a direct path to the file using '--weights_path'.")

    cfg = load_config(f"{config.ROOT_DIR}/configs/{args.config}")
    if args.model:
        cfg['model']['name'] = args.model

    device = get_device()
    model_name = cfg['model']['name'].lower().strip()
    print(f"[*] Visualizing results | Mode: {args.mode.upper()} | Model: {model_name.upper()}")

    # Generate learning curves (if run_dir is provided and kfold_history.json exists)
    if args.run_dir:
        history_json = os.path.join(args.run_dir, "kfold_history.json")
        if os.path.exists(history_json):
            print("[*] K-Fold history file detected. Generating loss convergence plots...")
            plot_learning_curves(args.run_dir)
            print(f"[+] Learning curve plots have been saved in the directory: {args.run_dir}")
        else:
            print("[-] No kfold_history.json file found in the specified run_dir. Skipping history plots.")

    if args.mode == "fold":
        save_path = os.path.join(args.run_dir, f"best_{model_name}_fold_{args.fold}.pth")
        output_subfolder = f"test_results_visual_fold_{args.fold}"
        output_base_dir = args.run_dir
    else:
        save_path = args.weights_path
        output_subfolder = "test_results_visual_single"
        output_base_dir = args.run_dir if args.run_dir else os.path.dirname(args.weights_path)

    if not os.path.exists(save_path):
        raise FileNotFoundError(f"[!] Specified weights file not found: {save_path}")

    print(f"[*] Analyzing weights file: {os.path.basename(save_path)}")
    state_dict = torch.load(save_path, map_location='cpu')
    first_key = list(state_dict.keys())[0] if state_dict.keys() else ""
    
    if first_key.startswith("models."):
        print("    -> [Ensemble Detected] Initializing unified model ensemble structure...")
        from src.models import SegmentationEnsemble
        model = SegmentationEnsemble(model_name=cfg['model']['name'], num_folds=5).to(device)
    else:
        print("    -> Initializing standard single model architecture...")
        model = get_model(cfg['model']['name']).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    test_images = glob.glob(os.path.join(config.DATA_DIR, "test", "*.jpg"))
    if not test_images:
        raise FileNotFoundError(f"[!] No images found in the test directory: {config.DATA_DIR}/test")

    test_results_path = os.path.join(output_base_dir, output_subfolder)
    print(f"[*] Generating mask overlays for {len(test_images)} test images...")
    
    generate_split_outputs(
        model, 
        device, 
        test_images, 
        test_results_path,
        max_images=None  # Generate visualizations for all frames in the test set
    )
    
    print(f"\n[======= SUCCESS =======]")
    print(f"[+] Visual prediction results saved in a separate directory:")
    print(f"    {test_results_path}")

if __name__ == "__main__":
    main()