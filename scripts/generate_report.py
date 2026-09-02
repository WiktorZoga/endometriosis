import os
import sys
import glob
import time
import torch
import numpy as np
import pandas as pd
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

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def parse_model_name_from_file(filename):
    """
    Automatycznie wyciąga czystą nazwę architektury z nazwy pliku .pth,
    obsługując unet++, rt-detr, swin oraz unet.
    """
    fname_lower = filename.lower()
    if "unet++" in fname_lower or "unet_plus_plus" in fname_lower:
        return "unet++"
    if "rt-detr" in fname_lower or "rt_detr" in fname_lower:
        return "rt-detr"
    if "swin" in fname_lower:
        return "swin"
    if "unet" in fname_lower:
        return "unet"
    return None

def main():
    device = get_device()
    print(f"[*] Initializing Dynamic Multi-Model Benchmarking on device: {device}")

    models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))
    print(f"[*] Scanning production model registry: {models_dir}")
    
    # Dynamiczne wyszukiwanie wszystkich plików wag .pth w folderze
    checkpoint_paths = glob.glob(os.path.join(models_dir, "*.pth"))
    if not checkpoint_paths:
        print("[-] Error: No checkpoint files (.pth) found in /models directory.")
        return

    print(f"[+] Found {len(checkpoint_paths)} checkpoint files to process.")

    # Przygotowanie plików testowych
    test_files = glob.glob(os.path.join(config.DATA_DIR, "test", "*.jpg"))
    if not test_files:
        print("[-] Error: Isolated test dataset not found.")
        return

    report_rows = []

    for weight_path in sorted(checkpoint_paths):
        filename = os.path.basename(weight_path)
        m_name = parse_model_name_from_file(filename)
        
        if not m_name:
            print(f"[-] Skipping unknown weight file naming pattern: {filename}")
            continue

        print(f"\n[+] Processing checkpoint: {filename} (Detected architecture: {m_name.upper()})")

        # Dynamiczne dopasowanie pliku konfiguracyjnego YAML dla danego modelu
        config_filename = f"{m_name}.yaml" if m_name != "unet++" else "unet++.yaml"
        config_path = os.path.join(config.ROOT_DIR, "configs", config_filename)
        
        if not os.path.exists(config_path):
            config_path = os.path.join(config.ROOT_DIR, "configs", "default.yaml")
            
        cfg = load_config(config_path)
        criterion = get_criterion(cfg['training']['criterion'])

        # Budowanie Dataloadera ze spójnym batchem z konfiguracji danego modelu
        test_loader = DataLoader(
            GlendaDataset(test_files, transform=get_val_transforms()), 
            batch_size=cfg['training']['batch_size'], 
            shuffle=False
        )

        # Wczytanie i inspekcja struktury pliku wag
        state_dict = torch.load(weight_path, map_location='cpu')
        first_key = list(state_dict.keys())[0] if state_dict.keys() else ""
        
        # Architektura masowa: Ansambl vs Pojedynczy checkpoint
        if first_key.startswith("models."):
            from src.models import SegmentationEnsemble
            
            # Automatyczne zliczanie faktycznej ilości foldów spakowanych w pliku
            all_fold_indices = [
                int(key.split('.')[1]) 
                for key in state_dict.keys() 
                if key.startswith("models.") and key.split('.')[1].isdigit()
            ]
            detected_folds = max(all_fold_indices) + 1 if all_fold_indices else 5
            
            model = SegmentationEnsemble(model_name=m_name, num_folds=detected_folds).to(device)
            m_type = f"Ensemble ({detected_folds}-Fold)"
        else:
            model = get_model(m_name).to(device)
            # Wyciągamy informację o foldzie z nazwy pliku, jeśli istnieje (np. best_unet_fold_1.pth)
            if "fold" in filename.lower():
                import re
                fold_num = re.findall(r'fold_(\d+)', filename.lower())
                m_type = f"Single Fold (Fold {fold_num[0]})" if fold_num else "Single Fold / Baseline"
            else:
                m_type = "Single Fold / Baseline"

        model.load_state_dict(state_dict)
        model.eval()

        # Pomiar zasobów sieci i wielkości pliku
        params_m = count_parameters(model) / 1e6
        file_size_mb = os.path.getsize(weight_path) / (1024 * 1024)

        # Pomiar latencji (Inference Latency)
        dummy_input = torch.randn(1, 3, 256, 256).to(device)
        with torch.no_grad():
            for _ in range(5): _ = model(dummy_input)  # Warmup
            
            start_time = time.perf_counter()
            for _ in range(20): _ = model(dummy_input)
            latency = ((time.perf_counter() - start_time) / 20) * 1000

        # Ewaluacja jakości masek
        _, test_dice, test_iou = evaluate(model, test_loader, criterion, device)
        
        if hasattr(test_dice, 'item'): test_dice = test_dice.item()
        if hasattr(test_iou, 'item'): test_iou = test_iou.item()

        report_rows.append({
            "File Name": filename,
            "Architecture": m_name.upper(),
            "Configuration": m_type,
            "Parameters": f"{params_m:.2f} M",
            "Weight Size": f"{file_size_mb:.1f} MB",
            "Test Mean Dice": f"{test_dice:.4f}",
            "Test Mean IoU": f"{test_iou:.4f}",
            "Inference Latency": f"{latency:.1f} ms"
        })

    # Generowanie i zapis raportu w formacie Markdown
    if report_rows:
        df = pd.DataFrame(report_rows)
        md_table = df.to_markdown(index=False)
        
        report_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'outputs', 'benchmark_report.md'))
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# 📊 Automated Multi-Model Architectural Benchmark Report\n\n")
            f.write(md_table)
            
        print(f"\n[======= SUCCESS =======]\n[+] Exported complete repository report to:\n    {report_path}\n")
        print(md_table)
    else:
        print("[-] Error: No valid architecture files could be compiled into the report.")

if __name__ == "__main__":
    main()
