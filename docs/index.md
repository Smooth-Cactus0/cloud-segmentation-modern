---
layout: default
title: Cloud Segmentation — 2026 Approach
---

# Beating the 2019 Cloud Segmentation Winners with Modern CV

## The Competition

In 2019, Kaggle hosted the [Understanding Clouds from Satellite Images](https://www.kaggle.com/competitions/understanding_cloud_organization/overview) challenge. The goal: identify four distinct cloud organization patterns in satellite imagery — Fish, Flower, Gravel, and Sugar.

This is a multi-label semantic segmentation problem. A single image can contain multiple cloud types simultaneously, and the task requires producing pixel-level masks for each class. Performance is measured by the Dice coefficient.

With 5,546 training images (relatively small by deep learning standards) and highly variable mask shapes, this competition tested generalization, augmentation strategy, and post-processing as much as raw model capacity.

## What the 2019 Winners Did

The top solutions in 2019 shared common themes:

- **EfficientNet encoders** (B5/B7) pre-trained on ImageNet
- **UNet or FPN decoders** for segmentation
- **Separate classification models** to predict class presence before applying masks
- **Heavy test-time augmentation** (TTA) and multi-model ensembles
- **Threshold tuning** — different optimal thresholds per class

The winning Dice score was approximately 0.653. These solutions represented the state of the art in 2019.

## What Changed in 6 Years

Since 2019, the computer vision landscape has changed dramatically:

| Innovation | 2019 | 2026 |
|---|---|---|
| Architectures | ResNet, EfficientNet | ConvNeXt, ViT, SegFormer |
| Pre-training | ImageNet-1k (1.2M images) | ImageNet-22k, ADE20K, self-supervised |
| Segmentation | UNet, FPN | UNet++, Mask2Former, SegFormer |
| Multi-task | Rare, complex | Native, standard |
| Training | Adam + manual LR | AdamW + CosineAnnealing + SWA |
| Augmentation | Fixed pipelines | Progressive, CutMix, MixUp |

## Our Approach

### Architecture

We use two architecturally diverse models in an ensemble:

**Model A: ConvNeXt-Small + UNet++**
ConvNeXt (2022) modernizes the ResNet design using ideas from Vision Transformers — larger kernels, depthwise convolutions, layer norm — while remaining purely convolutional. We pair it with UNet++ (a stronger variant of UNet with nested skip connections) and add a classification head via Global Average Pooling on the deepest encoder features.

**Model B: SegFormer-B3**
SegFormer (2021) uses a hierarchical Transformer encoder with an efficient MLP decoder. Unlike pure ViTs, it produces multi-scale features suitable for dense prediction. Pre-trained on ADE20K (150-class semantic segmentation), it has strong priors for recognizing visual patterns.

Both models output:
- Segmentation logits (4 × H × W)
- Classification logits (4,) — shared encoder, auxiliary task

### Multi-task Learning

The classification head is trained jointly with segmentation using:

```
Loss = α × (BCE_seg + weighted_Dice_seg) + β × BCE_cls
```

With α=1.0, β=0.5 — the classification task is auxiliary. It guides the shared encoder to be class-discriminative without dominating the segmentation loss. At inference, the classification probability acts as a gate: if the model isn't confident a class is present, its segmentation mask is discarded.

### Progressive Augmentation

With only ~5,500 training images, augmentation is critical. But starting with heavy augmentation too early can prevent the model from learning basic features. We use three stages:

- **Epochs 1–10 (Warmup)**: Horizontal flip + resize only
- **Epochs 11–25 (Moderate)**: + ShiftScaleRotate, RandomBrightnessContrast
- **Epochs 26–40 (Heavy)**: + CoarseDropout, GridDistortion, ElasticTransform

### Post-Processing Pipeline

1. **Classification gate**: Zero out masks for classes with cls_prob < cls_threshold
2. **Segmentation threshold**: Binarize remaining masks at seg_threshold
3. **Minimum size filter**: Remove masks with fewer than min_size pixels
4. All three thresholds are tuned per-class on validation data via grid search

## Results

*To be updated after Kaggle submission*

## Code

All code is available at [github.com/Smooth-Cactus0/cloud-segmentation-modern](https://github.com/Smooth-Cactus0/cloud-segmentation-modern)

**Author**: Alexy Louis
