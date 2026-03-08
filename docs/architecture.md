---
layout: default
title: Architecture Details
---

# Architecture Details

## ConvNeXt + UNet++

ConvNeXt-Small has 6 stages producing feature maps at 4×, 8×, 16×, 32× downsampling. Since UNet++ requires a 2× feature map (which ConvNeXt's patch stem doesn't produce), we add a lightweight stem convolution (Conv2d stride-2, 64 channels) to fill that level.

The full feature pyramid fed to UNet++ is:
```
Input (1×, 3ch) → Stem conv (2×, 64ch) → Stage 0 (4×, 96ch) → Stage 1 (8×, 192ch) → Stage 2 (16×, 384ch) → Stage 3 (32×, 768ch)
```

UNet++ uses nested skip connections that densely aggregate features from all encoder levels, producing richer representations than the original UNet's direct skip connections.

The classification head uses Global Average Pooling on the 768-channel Stage 3 features → Dropout(0.3) → Linear(768, 4).

## SegFormer

SegFormer-B3 uses a Mix Transformer encoder (hierarchical, with overlapping patch merging) producing 4 scales of features: [64, 128, 320, 512] channels at H/4, H/8, H/16, H/32 resolution.

Our custom decoder projects all 4 scales to 256 channels, upsamples to H/4 resolution, concatenates, and applies a 1×1 fusion convolution before the segmentation head.

The classification head uses GAP on the 512-channel deepest features → Dropout(0.3) → Linear(512, 4).

## Training Details

- **Optimizer**: AdamW with differential LRs (encoder: 1e-4, decoder/heads: 1e-3)
- **Scheduler**: CosineAnnealingWarmRestarts (T_0=10, T_mult=2)
- **Precision**: FP16 mixed precision (AMP)
- **SWA**: Stochastic Weight Averaging over last 20% of training
- **Early stopping**: patience=7 epochs on val mean Dice

## Ensemble

Ensemble inference averages sigmoid probabilities from all 10 models (5 ConvNeXt folds + 5 SegFormer folds) before thresholding. This gives more calibrated predictions than per-model thresholding.

TTA uses horizontal flip: average predictions from original and flipped image.
