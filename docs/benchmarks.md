---
layout: default
title: Benchmarks
---

# Benchmarks

## Comparison vs 2019 Winners

*Results will be updated after training and Kaggle submission*

| Model | Fish | Flower | Gravel | Sugar | Mean Dice |
|-------|------|--------|--------|-------|-----------|
| ConvNeXt-UNet++ (Ours) | TBD | TBD | TBD | TBD | TBD |
| SegFormer-B3 (Ours) | TBD | TBD | TBD | TBD | TBD |
| **Ensemble (Ours)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |
| 1st Place 2019 | ~0.680 | ~0.640 | ~0.580 | ~0.710 | ~0.653 |
| 3rd Place 2019 | ~0.665 | ~0.625 | ~0.560 | ~0.695 | ~0.636 |

## Class Difficulty

Based on EDA, class difficulty follows this pattern:

- **Sugar** (easiest): Large, diffuse regions — high prevalence, straightforward masks
- **Fish**: Organized cellular patterns — medium difficulty
- **Gravel**: Irregular, small-scale patterns — harder
- **Flower** (hardest): Open cells, often faint — lowest prevalence, hardest to segment

## Dataset Statistics

- Train: 5,546 images
- Test: 3,698 images
- Image size: 2100×1400 JPEG
- Training input: 384×576 (preserves 3:2 aspect ratio)

## Class Prevalence (from EDA)

| Class | Images with mask | Prevalence |
|-------|-----------------|------------|
| Fish | ~2,773 | ~50% |
| Flower | ~2,387 | ~43% |
| Gravel | ~2,938 | ~53% |
| Sugar | ~3,770 | ~68% |
