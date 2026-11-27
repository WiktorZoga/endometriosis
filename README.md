# Endometriosis Lesion Segmentation

Binary semantic segmentation of endometriosis lesions in laparoscopic frames from the GLENDA v1 Roboflow dataset. The repository contains four segmentation architectures, image-level cross-validation, fold ensembling, test evaluation, and visual inference utilities.

## Dataset and task

- Dataset: GLENDA v1 Roboflow export.
- Task: binary lesion segmentation from COCO polygon annotations.
- Total dataset size: 980 images.
- Current local split: 912 train images, 30 valid images, and 38 test images.
- Training pools the train and valid directories (942 images) before image-level K-fold splitting.
- Test evaluation uses the isolated `Glenda-1/test/` directory (38 images).
- Input images are resized to `256 × 256` and normalized with ImageNet channel statistics.
- COCO polygons are collapsed into one binary foreground mask; the model output has one channel.

The local dataset already contains the exported images and generated masks. To download and prepare the dataset from Roboflow, set `ROBOFLOW_API_KEY` in `.env` and run:

```bash
# .env
ROBOFLOW_API_KEY=your_key_here
```

```bash
python scripts/prepare_dataset.py
```

## Implemented architectures

The model factory in `src/models.py` exposes:

- **U-Net** with a ResNet-34 encoder, ImageNet encoder weights, and a binary output head.
- **U-Net++** with a ResNet-34 encoder, ImageNet encoder weights, and a binary output head.
- **SwinUNETR** from MONAI with `feature_size=24` and a binary output head.
- **Custom ResNet-50 multi-scale segmentation model (`rt-detr` legacy name)**. It uses ResNet-50 feature maps at multiple scales and a convolutional fusion decoder. Despite the legacy name, it does not implement the RT-DETR transformer/query detection architecture.

The factory in `src/models.py` hardcodes those encoders. The `encoder` field in the YAML files is not read.

## Training and evaluation pipeline

```text
Roboflow COCO export
        │
        ├── polygon-to-mask conversion ──► binary masks
        ├── train + valid pool ──────────► image-level K-fold training
        │                                  └── best checkpoint per fold
        └── isolated test split ─────────► Dice and IoU evaluation

checkpoint(s) ──► optional probability-averaging ensemble ──► inference/overlays
```

Training uses Dice loss and Adam. The best checkpoint for each fold is selected by validation Dice. The data loaders use `training.batch_size` from the selected YAML. Until this fix, `scripts/train.py` built both loaders with batch size 8 and ignored that field, so U-Net (YAML batch 64) and SwinUNETR (YAML batch 4) were not trained at the batch size written in their configs. The default YAML configurations specify five folds, although only two SwinUNETR fold checkpoints are currently available locally.

`scripts/train.py` calls `wandb.init`. Set `WANDB_MODE=disabled` to train without a W&B account.

## Repository structure

```text
configs/                    Model and training YAML configurations
scripts/                    Dataset preparation, training, evaluation, and inference CLIs
src/                        Dataset, model, loss, metric, and visualization code
Glenda-1/                   Local GLENDA dataset and generated masks (ignored)
models/                     Local checkpoints and ensembles (ignored)
outputs/                    Local run outputs and benchmark report (ignored)
docs/benchmark_results.md   Static record of the verified benchmark
requirements.txt            Python dependencies
```

## Setup and commands

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train using one of the existing configurations:

```bash
python scripts/train.py --config rt-detr.yaml
# Other configurations: unet.yaml, unet++.yaml, swin.yaml
```

Training writes fold checkpoints to a timestamped directory such as `outputs/run_YYYY-MM-DD_HH-MM-SS/`. Evaluate all fold checkpoints in a run directory:

```bash
python scripts/evaluate.py \
  --config rt-detr.yaml \
  --mode folds \
  --run_dir outputs/run_YYYY-MM-DD_HH-MM-SS
```

Evaluate one checkpoint:

```bash
python scripts/evaluate.py \
  --config rt-detr.yaml \
  --mode single \
  --model rt-detr \
  --weights_path models/best_rt-detr_fold_1.pth
```

Build an ensemble from the fold checkpoints in a run directory. The ensemble is written back into that run directory:

```bash
python scripts/build_ensemble.py \
  --model rt-detr \
  --run_dir outputs/run_YYYY-MM-DD_HH-MM-SS
```

Generate the local benchmark report from checkpoints in `models/`:

```bash
python scripts/generate_report.py
```

This writes `outputs/benchmark_report.md`; local `.pth` checkpoints are required.

Run single-image inference using an image from the actual test directory:

```bash
python scripts/inference.py \
  --image Glenda-1/test/c_61_v_-video_1991-mp4-_f_140_jpg.rf.1cb12bd7e19c5ea818667a6ce63f2427.jpg \
  --model rt-detr \
  --weights models/ensemble_rt-detr_unified.pth \
  --output outputs/prediction.png
```

Generate test-set overlays for a checkpoint:

```bash
python scripts/visualize_results.py \
  --config rt-detr.yaml \
  --mode single \
  --weights_path models/ensemble_rt-detr_unified.pth
```

## Verified benchmark

The complete static record is available in [`docs/benchmark_results.md`](docs/benchmark_results.md). The values below are copied from the existing local benchmark artifact; they were not rerun during this documentation cleanup.

| Model | Configuration | Dice | IoU | Parameters | Weight size | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | single fold 1 | 0.4814 | 0.3170 | 24.44 M | 93.4 MB | 17.1 ms |
| U-Net++ | single fold 1 | 0.5300 | 0.3690 | 26.08 M | 99.7 MB | 31.3 ms |
| SwinUNETR | single fold 1 | 0.3160 | 0.1963 | 6.30 M | 24.3 MB | 37.6 ms |
| Custom ResNet-50 multi-scale model | single fold 1 | 0.5064 | 0.3491 | 28.15 M | 107.7 MB | 19.1 ms |
| U-Net | 5-fold ensemble | 0.5203 | 0.3517 | 122.18 M | 466.9 MB | 104.6 ms |
| U-Net++ | 5-fold ensemble | 0.5614 | 0.4171 | 130.39 M | 498.4 MB | 299.7 ms |
| SwinUNETR | 2-fold ensemble | 0.3542 | 0.2234 | 12.61 M | 48.5 MB | 79.1 ms |
| Custom ResNet-50 multi-scale model | 5-fold ensemble | 0.5190 | 0.3609 | 140.77 M | 538.7 MB | 97.1 ms |

The benchmark uses the 38-image test set and measures latency with a `1 × 3 × 256 × 256` input after 5 warmup and 20 measured forward passes. The hardware used was not recorded, so latency is not a portable hardware benchmark. Pretrained `.pth` files are local ignored artifacts and are not included in the repository.

## Limitations and reproducibility

- K-fold splitting is currently image-level. Filenames indicate that images may originate from common source videos, so related frames may occur in different folds. This creates a possible correlation-leakage risk; future evaluation should use grouped/video-level splitting.
- The isolated test set contains only 38 images.
- SwinUNETR currently has only two available fold checkpoints, so its local ensemble is 2-fold rather than 5-fold.
- Dice and IoU are averages of per-batch scores. Each batch score is one Dice/IoU over every pixel in that batch. `scripts/generate_report.py` uses each model's YAML batch size, so the published U-Net number (batch 64, which is one batch on 38 images) and the SwinUNETR number (batch 4) are not the same aggregation. The metric code was not changed, and the table was not recomputed.
- The latency timer in `scripts/generate_report.py` does not synchronize CUDA or MPS around the timed forwards. The hardware was not recorded, so those milliseconds are not a portable device measurement.
- A missing mask file becomes an all-zero mask. That is silent, including for a path typo.
