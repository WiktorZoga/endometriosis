# Endometriosis Segmentation Project

An automated segmentation system for endometriosis lesions in laparoscopic images, leveraging state-of-the-art architectures including U-Net, U-Net++, and Swin-UNETR.

## 1. Installation
1. Clone the repository.
2. Create a virtual environment: `python -m venv .venv`.
3. Activate the environment and install dependencies:
```bash
pip install -r requirements.txt

```

## 2. Project Structure
```text
├── configs/          # Experiment configurations (YAML)
├── data/             # Training and test datasets
├── notebooks/        # Analytical notebooks and showcase
├── scripts/          # Execution engines (train, evaluate, inference)
├── src/              # Source code library (dataset, models, engine)
└── outputs/          # Logs, model weights, and visualization plots
```

## 3. Data Preparation
Setup your .env file with ROBOFLOW_API_KEY. Then, download and process the GLENDA dataset:
```bash
python scripts/prepare_dataset.py
```

## 4. Training

Use the `train.py` script to execute the training process with K-Fold cross-validation:

```bash
python scripts/train.py --config default.yaml

```
where `default.yaml` is a name of your config file inside `configs/`.

### 5. Evaluation

After training, evaluate the ensemble of models on the test dataset:

```bash
python scripts/evaluate.py --run_dir outputs/run_TIMESTAMP --config default.yaml
```
### 6. Visualization

Generate overlays for visual verification of model predictions:

```bash
python scripts/visualize_results.py --run_dir outputs/run_TIMESTAMP --fold 1

```
where fold is a index of K-Fold you want to visualize.

## 6. Inference
Perform segmentation on a single image:
```bash
python main.py --image path/to/image.jpg --model unet
```

## 📊 Research Methodology

This project employs a systematic approach to medical image analysis:

* **Augmentations**: Techniques such as `HorizontalFlip`, `Rotate`, and `CoarseDropout` are utilized to improve model generalizability.
* **Cross-Validation**: K-Fold CV mitigates overfitting and provides a statistical variance estimate (Mean ± Std), which is critical for small medical datasets.

## 🏆 Project Status

* [x] K-Fold pipeline integration.
* [x] U-Net++ architecture support.
* [x] Swin-UNETR implementation.
* [ ] Hyperparameter tuning automation (via W&B Sweeps).