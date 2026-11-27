import os
import sys
import glob
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
import argparse
import wandb

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src import config
from src.config_loader import load_config
from src.utils import set_seed, get_device, get_run_dir
from src.transforms import get_train_transforms, get_val_transforms
from src.dataset import GlendaDataset
from src.models import get_model
from src.engine import train_one_epoch, evaluate
from src.losses import get_criterion

def get_all_image_paths():
    train_imgs = glob.glob(os.path.join(config.DATA_DIR, "train", "*.jpg"))
    valid_imgs = glob.glob(os.path.join(config.DATA_DIR, "valid", "*.jpg"))
    return train_imgs + valid_imgs

def main():
    parser = argparse.ArgumentParser(description="Model training - K-fold Cross-Validation")
    parser.add_argument("--config", type=str, default="default.yaml", help="Name of config file inside ./configs/")
    
    # Model parameters
    parser.add_argument("--model", type=str, default=None, help="Model name (unet, unet++, swin)")
    parser.add_argument("--theshold", type=float, default=None, help="Prediction theshold")
    
    # Training parameters
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--n_folds", type=int, default=None, help="Number of folds in Cross-Validation")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--criterion", type=str, default=None, help="Loss functions (e.g. dice)")
    parser.add_argument("--weight_decay", type=float, default=None)
    
    args = parser.parse_args()

    cfg = load_config(f"{config.ROOT_DIR}/configs/{args.config}")

    updates = {
        "model": ("model", "name"),
        "theshold": ("model", "theshold"),
        
        "batch_size": ("training", "batch_size"),
        "epochs": ("training", "epochs"),
        "lr": ("training", "lr"),
        "n_folds": ("training", "n_folds"),
        "seed": ("training", "seed"),
        "criterion": ("training", "criterion"),
        "weight_decay": ("training", "weight_decay"),
        
    }

    for arg_name, (section, key) in updates.items():
        val = getattr(args, arg_name)
        if val is not None:
            cfg[section][key] = val

    set_seed(cfg['training']['seed'])

    device = get_device()
    run_dir, timestamp = get_run_dir()
    
    print(f"[*] Starting {cfg['training']['n_folds']}-Fold Training on {device}. Run dir: {run_dir}")

    all_images = get_all_image_paths()
    print(f"[*] Total pooled images for CV: {len(all_images)}")

    kf = KFold(n_splits=cfg['training']['n_folds'], shuffle=True, random_state=cfg['training']['seed'])
    
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(all_images)):
        print(f"\n" + "="*40)
        print(f"FOLD {fold + 1}/{cfg['training']['n_folds']}")
        print("="*40)

        wandb.init(
            project="endometriosis-segmentation", 
            name=f"{cfg['model']['name'].upper()}_Fold_{fold+1}_{timestamp}",
            group=f"{cfg['model']['name'].upper()}_KFold_{os.path.basename(run_dir)}",
            reinit=True
        )

        train_imgs = [all_images[i] for i in train_idx]
        val_imgs = [all_images[i] for i in val_idx]

        train_ds = GlendaDataset(train_imgs, transform=get_train_transforms())
        val_ds = GlendaDataset(val_imgs, transform=get_val_transforms())

        batch_size = cfg["training"]["batch_size"]
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = get_model(cfg['model']['name']).to(device)
        criterion = get_criterion(criterion_name=cfg['training']['criterion'])
        optimizer = optim.Adam(model.parameters(), lr=cfg['training']['lr'], weight_decay=cfg['training']['weight_decay'])

        best_val_dice = 0.0
        epochs = cfg['training']['epochs']

        for epoch in range(epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_dice, val_iou = evaluate(model, val_loader, criterion, device)

            print(f"Epoch {epoch+1:02d}/{epochs} | Loss: T={train_loss:.4f}, V={val_loss:.4f} | Dice: {val_dice:.4f} | IoU: {val_iou:.4f}")

            wandb.log({
                "train_loss": train_loss, "val_loss": val_loss,
                "val_dice": val_dice, "val_iou": val_iou, "epoch": epoch + 1
            })

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                # Save weights from the best fold (for inference)
                save_path = os.path.join(run_dir, f"best_{cfg['model']['name']}_fold_{fold+1}.pth")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)

        fold_results.append(best_val_dice)
        print(f"[*] Fold {fold+1} Finished. Best Dice: {best_val_dice:.4f}")
        wandb.finish()

    # Final report at the end of the script
    avg_dice = sum(fold_results) / len(fold_results)
    print("\n" + "="*40)
    print(f"CROSS-VALIDATION RESULTS ({cfg['model']['name'].upper()})")
    for i, res in enumerate(fold_results):
        print(f"Fold {i+1}: Dice = {res:.4f}")
    print(f"AVERAGE DICE: {avg_dice:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()