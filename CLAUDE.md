# CLAUDE.md — Cloud Segmentation Project

## Project Overview
Modern approach to the Kaggle "Understanding Clouds from Satellite Images" competition (2019).
Goal: beat the original winning solutions using 2026 SOTA techniques.

## Quick Commands

### Local prototyping (GTX 1050)
python scripts/train.py --config configs/convnext_unetpp.yaml --fast_dev_run
python scripts/train.py --config configs/convnext_unetpp.yaml --fold 0 --epochs 5

### Run tests
pytest tests/ -v

### Make folds
python scripts/make_folds.py

## Architecture
- Model A: ConvNeXt-Small + UNet++ (segmentation_models_pytorch) + classification head
- Model B: SegFormer-B3 (HuggingFace) + classification head
- Multi-task loss: alpha*(BCE + weighted_Dice)_seg + beta*BCE_cls
- Ensemble: average sigmoid probabilities, per-class threshold tuning

## Data
- Located in `understanding_cloud_organization/` (gitignored)
- 5,546 train images, 3,698 test images, 2100x1400 JPEG
- 4 classes: Fish, Flower, Gravel, Sugar
- Labels: RLE-encoded masks in train.csv
- Folds: 5-fold multi-label stratified split saved to `data/folds.csv`

## Key Patterns
- `src/` is the importable package — notebooks and scripts both import from it
- Configs are YAML files in `configs/`
- PyTorch Lightning for training
- Progressive augmentation: conservative -> moderate -> heavy over epochs

## Python
- Local: `C:/Users/alexy/AppData/Local/Programs/Python/Python311/python.exe`
- Kaggle: system Python with GPU

## Git
- Author: Alexy Louis
- Co-author: Claude Opus 4.6
