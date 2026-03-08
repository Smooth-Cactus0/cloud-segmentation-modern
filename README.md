# Cloud Segmentation: Beating 2019 Winners with 2026 SOTA

> **Kaggle Competition**: [Understanding Clouds from Satellite Images](https://www.kaggle.com/competitions/understanding_cloud_organization/overview) (2019)
> **Metric**: Dice Coefficient | **Task**: Multi-label semantic segmentation

A modern approach to the cloud pattern segmentation challenge using 2026 state-of-the-art computer vision techniques. We combine a **ConvNeXt + UNet++** (CNN) and a **SegFormer** (Vision Transformer) into an ensemble that targets scores beyond the original competition winners.

## The Problem

Satellite images contain four distinct cloud organization patterns:

| Class | Description | Prevalence |
|-------|-------------|------------|
| Fish | Fish-scale pattern, organized convection | ~50% of images |
| Flower | Flower-like open cells, hexagonal structure | ~43% of images |
| Gravel | Gravel-like closed cells, irregular | ~53% of images |
| Sugar | Fine-grained, sugar-like texture | ~68% of images |

Each image can have 0-4 classes simultaneously. Labels are pixel-level segmentation masks encoded as run-length encoding (RLE).

## Our Approach

```
Satellite Image (2100×1400 JPEG)
         ↓
   Resize to 384×576
         ↓
   ┌─────────────┐    ┌──────────────┐
   │ ConvNeXt-S  │    │  SegFormer-  │
   │  + UNet++   │    │     B3       │
   │ + cls head  │    │ + cls head   │
   └──────┬──────┘    └──────┬───────┘
          │                  │
          └────────┬─────────┘
             Average sigmoid
             probabilities
                   ↓
         Classification gate
                   ↓
       Segmentation threshold
                   ↓
        Min-size filtering
                   ↓
          RLE encoded mask
```

### Key design decisions

- **Multi-task learning**: Classification head shares the encoder, giving the model a richer learning signal
- **Progressive augmentation**: Conservative → moderate → heavy over training epochs (avoids early over-regularization with only ~5.5k images)
- **Architectural diversity**: CNN (local texture) + Transformer (global structure) = genuinely complementary predictions
- **Per-class thresholds**: Optimal thresholds differ per class (Sugar is large/common, Flower is small/rare)

## Results

> Results will be updated after Kaggle submission

| Model | Fish | Flower | Gravel | Sugar | **Mean Dice** |
|-------|------|--------|--------|-------|--------------|
| ConvNeXt-UNet++ (Ours) | TBD | TBD | TBD | TBD | **TBD** |
| SegFormer-B3 (Ours) | TBD | TBD | TBD | TBD | **TBD** |
| **Ensemble (Ours)** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |
| 1st Place 2019 | ~0.680 | ~0.640 | ~0.580 | ~0.710 | ~0.653 |
| 3rd Place 2019 | ~0.665 | ~0.625 | ~0.560 | ~0.695 | ~0.636 |

## Project Structure

```
├── src/                       # Importable Python package
│   ├── dataset.py             # Dataset + RLE encode/decode
│   ├── losses.py              # BCE + weighted Dice multi-task loss
│   ├── metrics.py             # Dice coefficient metric
│   ├── augmentations.py       # Progressive augmentation pipeline
│   ├── lightning_module.py    # PyTorch Lightning training module
│   ├── postprocessing.py      # Threshold optimization + gating
│   └── models/
│       ├── convnext_seg.py    # ConvNeXt + UNet++ with cls head
│       ├── segformer_seg.py   # SegFormer with cls head
│       └── ensemble.py        # Multi-model inference
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory data analysis
│   ├── 02_convnext_train.ipynb # Kaggle training (ConvNeXt)
│   ├── 03_segformer_train.ipynb # Kaggle training (SegFormer)
│   ├── 04_ensemble_inference.ipynb # Ensemble + submission
│   └── 05_benchmarks.ipynb   # Architecture comparison
├── scripts/
│   ├── train.py               # Local training entry point
│   ├── inference.py           # Submission generation
│   └── make_folds.py          # 5-fold stratified split
├── configs/
│   ├── convnext_unetpp.yaml   # ConvNeXt config
│   └── segformer.yaml         # SegFormer config
└── docs/                      # GitHub Pages writeup
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate fold splits (needs train.csv)
python scripts/make_folds.py

# 3. Local smoke test (GTX 1050)
PYTHONPATH=. python scripts/train.py --config configs/convnext_unetpp.yaml --fold 0 --fast_dev_run

# 4. Full training (Kaggle P100/T4)
# Open notebooks/02_convnext_train.ipynb on Kaggle
```

## Acknowledgements

This work builds on the excellent solutions from the original 2019 competition:
- **1st Place**: [pudae/kaggle-understanding-clouds](https://github.com/pudae/kaggle-understanding-clouds)
- **3rd Place**: [naivelamb/kaggle-cloud-organization](https://github.com/naivelamb/kaggle-cloud-organization)

## Author

**Alexy Louis** — [GitHub](https://github.com/Smooth-Cactus0)

📖 [Full writeup and architecture details →](https://smooth-cactus0.github.io/cloud-segmentation-modern/)
