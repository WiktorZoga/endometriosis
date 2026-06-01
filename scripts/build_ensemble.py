import argparse
import os
import torch
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models import get_model, SegmentationEnsemble

def main():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--model", type=str, required=True, help="Model name (unet, rt-detr itp.)")
    parser.add_argument("--run_dir", type=str, required=True, help="Run folder path")
    args = parser.parse_args()

    weights_paths = sorted([
        os.path.join(args.run_dir, f) 
        for f in os.listdir(args.run_dir) 
        if f.startswith(f"best_{args.model.lower()}_fold_") and f.endswith(".pth")
    ])

    if not weights_paths:
        raise FileNotFoundError(f"[!] Weights for '{args.model}' not found at: {args.run_dir}")

    num_folds = len(weights_paths)
    print(f"[*] Found {num_folds} folds for {args.model}. Building Ensemble...")

    ensemble = SegmentationEnsemble(model_name=args.model, num_folds=num_folds)
    ensemble.load_fold_weights(weights_paths)

    output_path = os.path.join(args.run_dir, f"ensemble_{args.model.lower()}_unified.pth")
    torch.save(ensemble.state_dict(), output_path)
    
    print(f"\n[======= Success =======]")
    print(f"[+] Ensemble model saved at:")
    print(f"    {output_path}")

if __name__ == "__main__":
    main()