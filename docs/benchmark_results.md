# Benchmark Results

This document is a static record of the existing local benchmark artifact at
`outputs/benchmark_report.md`. The values were copied during the documentation
cleanup and were not rerun.

## Evaluation setup

- Dataset split: isolated `Glenda-1/test/` directory
- Test-set size: 38 images
- Benchmark input: `1 × 3 × 256 × 256`
- Latency measurement: 5 warmup forward passes followed by 20 measured forward passes
- Hardware: not recorded in the source artifact

## Results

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

The existing benchmark script computes Dice and IoU using the test loader and
reports averages of batch-level metrics. Each model's YAML batch size is used,
so U-Net (batch 64) and SwinUNETR (batch 4) do not share one aggregation on
the 38-image test set. The latency loop does not synchronize the device, and
the hardware was not recorded. These values were not recomputed. Only two
SwinUNETR fold checkpoints were available for the recorded local ensemble.
