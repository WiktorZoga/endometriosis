import os
import sys
import json
import numpy as np
import cv2
from dotenv import load_dotenv
from roboflow import Roboflow

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src import config

def convert_coco_to_masks(split_folder):
    """Converts _annotations.coco.json to binary masks PNG."""
    json_path = os.path.join(split_folder, "_annotations.coco.json")
    if not os.path.exists(json_path): return
    
    with open(json_path, 'r') as f:
        coco_data = json.load(f)

    images_info = {img['id']: img for img in coco_data['images']}
    from collections import defaultdict
    annotations_by_image = defaultdict(list)
    for ann in coco_data.get('annotations', []): 
        annotations_by_image[ann['image_id']].append(ann)

    print(f"[*] Processing masks for: {split_folder}...")
    for img_id, info in images_info.items():
        width, height = info['width'], info['height']
        mask = np.zeros((height, width), dtype=np.uint8)

        for ann in annotations_by_image[img_id]:
            for seg in ann['segmentation']:
                if len(seg) >= 6:
                    poly = np.array(seg).reshape((int(len(seg)/2), 2)).astype(np.int32)
                    cv2.fillPoly(mask, [poly], 255)

        safe_name = info['file_name'].replace(".jpg", ".png").replace(".JPG", ".png")
        cv2.imwrite(os.path.join(split_folder, f"mask_{safe_name}"), mask)

def convert_coco_to_yolo(split_folder):
    """Converts COCO annotations to YOLO format for RT-DETR."""
    json_path = os.path.join(split_folder, "_annotations.coco.json")
    if not os.path.exists(json_path): return

    labels_dir = os.path.join(split_folder, "labels")
    os.makedirs(labels_dir, exist_ok=True)

    with open(json_path, 'r') as f:
        data = json.load(f)

    images_info = {img['id']: img for img in data['images']}
    
    print(f"[*] Processing YOLO labels for: {split_folder}...")
    for ann in data.get('annotations', []):
        img_info = images_info[ann['image_id']]
        x_min, y_min, w, h = ann['bbox']
        img_w, img_h = img_info['width'], img_info['height']
        
        # Format YOLO (znormalizowane center_x, center_y, w, h)
        x_center, y_center = (x_min + w / 2.0) / img_w, (y_min + h / 2.0) / img_h
        norm_w, norm_h = w / img_w, h / img_h
        class_id = ann['category_id'] - 1 
        
        txt_name = img_info['file_name'].replace(".jpg", ".txt")
        with open(os.path.join(labels_dir, txt_name), 'a') as f:
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}\n")

if __name__ == "__main__":
    print("1. Downloading data from Roboflow...")
    load_dotenv()
    API_KEY = os.getenv("ROBOFLOW_API_KEY")
    if not API_KEY: raise ValueError("NO ROBOFLOW_API_KEY in .env")

    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace("university-bwrcv").project("glenda")
    dataset = project.version(1).download("coco-segmentation")
    print(f"[+] Data downloaded to: {dataset.location}")

    print("\n2. Converting adnotations (Masks & YOLO) ...")
    if not os.path.exists(config.OUTPUT_DIR):
        os.mkdir(config.OUTPUT_DIR)

    for split in ["train", "valid", "test"]:
        split_dir = os.path.join(dataset.location, split)
        if os.path.exists(split_dir):
            convert_coco_to_masks(split_dir)
            convert_coco_to_yolo(split_dir) # Generujemy również pliki dla RT-DETR
            
    print("\n[+] Success! Dataset ready for Segmentation & Detection.")