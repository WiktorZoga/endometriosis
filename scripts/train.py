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
from src.utils import set_seed, get_device, get_run_dir
from src.transforms import get_train_transforms, get_val_transforms
from src.dataset import GlendaDataset
from src.models import get_model
from src.engine import train_one_epoch, evaluate
from src.losses import get_criterion

def get_all_image_paths():
    """Zbiera wszystkie obrazki z train i valid, tworząc zbiór do K-Fold."""
    train_imgs = glob.glob(os.path.join(config.DATA_DIR, "train", "*.jpg"))
    valid_imgs = glob.glob(os.path.join(config.DATA_DIR, "valid", "*.jpg"))
    return train_imgs + valid_imgs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="unet", help="unet or swin")
    parser.add_argument("--folds", type=int, default=5, help="Number of K-Fold splits")
    parser.add_argument("--epochs", type=int, default=20, help="Numer of training epochs")
    args = parser.parse_args()

    set_seed(config.SEED)
    device = get_device()
    run_dir, timestamp = get_run_dir()
    
    print(f"[*] Starting {args.folds}-Fold Training on {device}. Run dir: {run_dir}")

    all_images = get_all_image_paths()
    print(f"[*] Total pooled images for CV: {len(all_images)}")

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=config.SEED)
    
    # Przechowujemy wyniki, aby wyciągnąć średnią na koniec
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(all_images)):
        print(f"\n" + "="*40)
        print(f"FOLD {fold + 1}/{args.folds}")
        print("="*40)

        # Inicjalizacja W&B dla danego foldu
        wandb.init(
            project="endometriosis-segmentation", 
            name=f"{args.model.upper()}_Fold_{fold+1}_{timestamp}",
            group=f"{args.model.upper()}_KFold_{os.path.basename(run_dir)}",
            reinit=True
        )

        train_imgs = [all_images[i] for i in train_idx]
        val_imgs = [all_images[i] for i in val_idx]

        train_ds = GlendaDataset(train_imgs, transform=get_train_transforms())
        val_ds = GlendaDataset(val_imgs, transform=get_val_transforms())

        train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

        # Inicjalizujemy model "od zera" dla każdego foldu
        model = get_model(args.model).to(device)
        criterion = get_criterion(name='combined')
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

        best_val_dice = 0.0
        epochs = args.epochs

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
                # Zapisujemy wagi z najlepszego foldu (dla inference)
                save_path = os.path.join(run_dir, f"best_{args.model}_fold_{fold+1}.pth")
                torch.save(model.state_dict(), save_path)

        fold_results.append(best_val_dice)
        print(f"[*] Fold {fold+1} Finished. Best Dice: {best_val_dice:.4f}")
        wandb.finish()

    # Raport końcowy na końcu skryptu
    avg_dice = sum(fold_results) / len(fold_results)
    print("\n" + "="*40)
    print(f"CROSS-VALIDATION RESULTS ({args.model.upper()})")
    for i, res in enumerate(fold_results):
        print(f"Fold {i+1}: Dice = {res:.4f}")
    print(f"AVERAGE DICE: {avg_dice:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()