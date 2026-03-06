# Cloud Segmentation — Modern Approach to Understanding Clouds from Satellite Images

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Beat the 2019 Kaggle competition winners using 2026 state-of-the-art techniques (ConvNeXt + SegFormer ensemble with multi-task learning), and present results as a polished portfolio piece with GitHub Pages.

**Architecture:** Multi-task semantic segmentation with two architecturally diverse models — ConvNeXt-Small + UNet++ (CNN) and SegFormer-B3 (Transformer) — each with a classification head for class presence prediction. Ensemble at inference, progressive augmentation during training, per-class threshold tuning for post-processing.

**Tech Stack:** PyTorch, PyTorch Lightning, segmentation_models_pytorch, HuggingFace transformers, timm, albumentations, pandas, scikit-learn, plotly, matplotlib

---

## Task 1: Project Scaffolding & CLAUDE.md

**Files:**
- Create: `CLAUDE.md`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `src/__init__.py`
- Create: `src/models/__init__.py`
- Create: `configs/.gitkeep`
- Create: `notebooks/.gitkeep`
- Create: `scripts/.gitkeep`
- Create: `docs/figures/.gitkeep`

**Step 1: Create `.gitignore`**

```gitignore
# Data (too large for git)
understanding_cloud_organization/
*.jpg
*.png

# Python
__pycache__/
*.pyc
*.pyo
.eggs/
*.egg-info/
dist/
build/

# Training artifacts
*.ckpt
*.pth
wandb/
lightning_logs/
catboost_info/

# IDE
.vscode/
.idea/
*.swp

# OS
.DS_Store
Thumbs.db

# Jupyter
.ipynb_checkpoints/

# Keep these
!docs/figures/*.png
!docs/figures/*.jpg
```

**Step 2: Create `requirements.txt`**

```
torch>=2.1.0
torchvision>=0.16.0
pytorch-lightning>=2.1.0
segmentation-models-pytorch>=0.3.3
transformers>=4.36.0
timm>=0.9.12
albumentations>=1.3.1
opencv-python-headless>=4.8.0
pandas>=2.1.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.8.0
seaborn>=0.13.0
plotly>=5.18.0
pyyaml>=6.0
tqdm>=4.66.0
iterstrat>=0.1.7
```

**Step 3: Create `CLAUDE.md`**

```markdown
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
- Multi-task loss: α*(BCE + weighted_Dice)_seg + β*BCE_cls
- Ensemble: average sigmoid probabilities, per-class threshold tuning

## Data
- Located in `understanding_cloud_organization/` (gitignored)
- 5,546 train images, 3,698 test images, 2100×1400 JPEG
- 4 classes: Fish, Flower, Gravel, Sugar
- Labels: RLE-encoded masks in train.csv
- Folds: 5-fold multi-label stratified split saved to `data/folds.csv`

## Key Patterns
- `src/` is the importable package — notebooks and scripts both import from it
- Configs are YAML files in `configs/`
- PyTorch Lightning for training
- Progressive augmentation: conservative → moderate → heavy over epochs

## Python
- Local: `C:/Users/alexy/AppData/Local/Programs/Python/Python311/python.exe`
- Kaggle: system Python with GPU

## Git
- Author: Alexy Louis
- Co-author: Claude Opus 4.6
```

**Step 4: Create `src/__init__.py` and `src/models/__init__.py`**

```python
# src/__init__.py
"""Cloud segmentation package."""
```

```python
# src/models/__init__.py
"""Segmentation models."""
```

**Step 5: Create placeholder directories with `.gitkeep`**

Empty `.gitkeep` files in `configs/`, `notebooks/`, `scripts/`, `docs/figures/`.

**Step 6: Commit**

```bash
git add .gitignore requirements.txt CLAUDE.md src/ configs/ notebooks/ scripts/ docs/
git commit -m "feat: project scaffolding — structure, deps, CLAUDE.md

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 2: Dataset & RLE Utilities

**Files:**
- Create: `src/dataset.py`
- Create: `tests/test_dataset.py`

**Step 1: Write the failing tests**

```python
# tests/test_dataset.py
import numpy as np
import pandas as pd
import pytest

from src.dataset import rle_decode, rle_encode, CloudDataset


class TestRLE:
    def test_rle_decode_simple(self):
        """Decode a known RLE string to a mask."""
        # RLE: start=1, length=3 means pixels 0,1,2 are 1 (0-indexed)
        rle = "1 3"
        mask = rle_decode(rle, shape=(4, 4))
        # RLE is column-major: pixel 0=(0,0), pixel 1=(1,0), pixel 2=(2,0)
        assert mask[0, 0] == 1
        assert mask[1, 0] == 1
        assert mask[2, 0] == 1
        assert mask[3, 0] == 0
        assert mask.sum() == 3

    def test_rle_decode_empty(self):
        """Empty/NaN RLE returns zeros."""
        mask = rle_decode("", shape=(4, 4))
        assert mask.sum() == 0
        mask2 = rle_decode(np.nan, shape=(4, 4))
        assert mask2.sum() == 0

    def test_rle_roundtrip(self):
        """Encode then decode should return the same mask."""
        mask = np.zeros((1400, 2100), dtype=np.uint8)
        mask[100:200, 300:500] = 1
        rle = rle_encode(mask)
        decoded = rle_decode(rle, shape=(1400, 2100))
        np.testing.assert_array_equal(mask, decoded)

    def test_rle_encode_empty(self):
        """All-zero mask encodes to empty string."""
        mask = np.zeros((4, 4), dtype=np.uint8)
        rle = rle_encode(mask)
        assert rle == ""


class TestCloudDataset:
    @pytest.fixture
    def sample_df(self, tmp_path):
        """Create a minimal dataset with a fake image."""
        img_dir = tmp_path / "train_images"
        img_dir.mkdir()
        # Create a small fake image (32x48x3)
        fake_img = np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8)
        import cv2
        cv2.imwrite(str(img_dir / "test001.jpg"), fake_img)

        df = pd.DataFrame({
            "Image_Label": [
                "test001.jpg_Fish", "test001.jpg_Flower",
                "test001.jpg_Gravel", "test001.jpg_Sugar",
            ],
            "EncodedPixels": [
                "1 100", "",  # Fish has mask, Flower empty
                "200 50", "500 30",  # Gravel and Sugar have masks
            ],
        })
        return df, str(img_dir)

    def test_dataset_length(self, sample_df):
        df, img_dir = sample_df
        ds = CloudDataset(df, img_dir, image_size=(384, 576), transforms=None)
        assert len(ds) == 1  # 1 unique image

    def test_dataset_getitem_shapes(self, sample_df):
        df, img_dir = sample_df
        ds = CloudDataset(df, img_dir, image_size=(384, 576), transforms=None)
        sample = ds[0]
        assert sample["image"].shape == (3, 384, 576)
        assert sample["mask"].shape == (4, 384, 576)
        assert sample["label"].shape == (4,)

    def test_dataset_labels_from_masks(self, sample_df):
        df, img_dir = sample_df
        ds = CloudDataset(df, img_dir, image_size=(384, 576), transforms=None)
        sample = ds[0]
        # Fish=1, Flower=0, Gravel=1, Sugar=1
        assert sample["label"][0] == 1.0  # Fish has mask
        assert sample["label"][1] == 0.0  # Flower empty
        assert sample["label"][2] == 1.0  # Gravel has mask
        assert sample["label"][3] == 1.0  # Sugar has mask
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dataset.py -v`
Expected: FAIL (ImportError — src.dataset doesn't exist yet)

**Step 3: Implement `src/dataset.py`**

```python
"""Dataset and RLE utilities for cloud segmentation."""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CLASSES = ["Fish", "Flower", "Gravel", "Sugar"]


def rle_decode(rle_string: str, shape: tuple[int, int]) -> np.ndarray:
    """Decode run-length encoded string to binary mask.

    Args:
        rle_string: RLE string (space-separated start/length pairs, 1-indexed, column-major)
        shape: (height, width) of the output mask

    Returns:
        Binary mask of shape (height, width), dtype uint8
    """
    h, w = shape
    mask = np.zeros(h * w, dtype=np.uint8)

    if not isinstance(rle_string, str) or rle_string.strip() == "":
        return mask.reshape(h, w, order="F")

    parts = list(map(int, rle_string.split()))
    starts = parts[0::2]
    lengths = parts[1::2]

    for start, length in zip(starts, lengths):
        start -= 1  # convert to 0-indexed
        mask[start : start + length] = 1

    return mask.reshape(h, w, order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode binary mask to run-length encoded string.

    Args:
        mask: Binary mask of shape (height, width), dtype uint8

    Returns:
        RLE string (1-indexed, column-major)
    """
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0]
    runs[0::2] += 1  # convert to 1-indexed starts
    runs[1::2] -= runs[0::2]  # convert ends to lengths
    if len(runs) == 0:
        return ""
    return " ".join(map(str, runs))


class CloudDataset(Dataset):
    """Dataset for cloud segmentation with multi-task labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        image_size: tuple[int, int] = (384, 576),
        transforms=None,
    ):
        self.df = df
        self.image_dir = image_dir
        self.image_size = image_size  # (H, W)
        self.transforms = transforms

        # Group by image — each image has 4 rows (one per class)
        self.image_ids = df["Image_Label"].apply(lambda x: x.split("_")[0]).unique()

        # Build lookup: image_id -> {class_name: rle_string}
        self.labels = {}
        for _, row in df.iterrows():
            parts = row["Image_Label"].rsplit("_", 1)
            img_id, cls_name = parts[0], parts[1]
            if img_id not in self.labels:
                self.labels[img_id] = {}
            rle = row["EncodedPixels"]
            self.labels[img_id][cls_name] = rle if isinstance(rle, str) else ""

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> dict:
        img_id = self.image_ids[idx]

        # Load image
        img_path = f"{self.image_dir}/{img_id}"
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]

        # Decode masks at original resolution, then resize
        masks = []
        for cls in CLASSES:
            rle = self.labels.get(img_id, {}).get(cls, "")
            mask = rle_decode(rle, shape=(orig_h, orig_w))
            masks.append(mask)
        mask = np.stack(masks, axis=-1)  # (H, W, 4)

        # Resize
        h, w = self.image_size
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if mask.ndim == 2:
            mask = mask[:, :, np.newaxis]

        # Apply augmentations
        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # Convert to tensors: image (C,H,W) float32 [0,1], mask (4,H,W) float32
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).permute(2, 0, 1).float()

        # Classification labels: 1 if mask is non-empty for that class
        label = (mask.sum(dim=(1, 2)) > 0).float()  # shape (4,)

        return {"image": image, "mask": mask, "label": label, "image_id": img_id}
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dataset.py -v`
Expected: All 6 tests PASS

**Step 5: Commit**

```bash
git add src/dataset.py tests/test_dataset.py
git commit -m "feat: dataset with RLE encode/decode and multi-task labels

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 3: Loss Functions

**Files:**
- Create: `src/losses.py`
- Create: `tests/test_losses.py`

**Step 1: Write failing tests**

```python
# tests/test_losses.py
import torch
import pytest

from src.losses import DiceLoss, CloudSegmentationLoss


class TestDiceLoss:
    def test_perfect_prediction(self):
        """Perfect overlap should give loss near 0."""
        pred = torch.ones(2, 4, 32, 32)  # logits (high positive = confident 1)
        target = torch.ones(2, 4, 32, 32)
        loss = DiceLoss()(pred, target)
        assert loss.item() < 0.05

    def test_worst_prediction(self):
        """No overlap should give loss near 1."""
        pred = torch.ones(2, 4, 32, 32) * -10  # confident 0
        target = torch.ones(2, 4, 32, 32)
        loss = DiceLoss()(pred, target)
        assert loss.item() > 0.9

    def test_empty_mask(self):
        """Both empty should give low loss."""
        pred = torch.ones(2, 4, 32, 32) * -10
        target = torch.zeros(2, 4, 32, 32)
        loss = DiceLoss()(pred, target)
        assert loss.item() < 0.05


class TestCloudSegmentationLoss:
    def test_output_is_scalar(self):
        seg_logits = torch.randn(2, 4, 32, 32)
        seg_targets = torch.randint(0, 2, (2, 4, 32, 32)).float()
        cls_logits = torch.randn(2, 4)
        cls_targets = torch.randint(0, 2, (2, 4)).float()
        loss_fn = CloudSegmentationLoss()
        loss = loss_fn(seg_logits, seg_targets, cls_logits, cls_targets)
        assert loss.dim() == 0  # scalar

    def test_class_weights_change_loss(self):
        """Different class weights should produce different loss values."""
        seg_logits = torch.randn(2, 4, 32, 32)
        seg_targets = torch.zeros(2, 4, 32, 32)
        seg_targets[:, 0, :, :] = 1  # only class 0 present
        cls_logits = torch.randn(2, 4)
        cls_targets = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]]).float()

        loss_uniform = CloudSegmentationLoss(class_weights=[1, 1, 1, 1])
        loss_weighted = CloudSegmentationLoss(class_weights=[2, 1, 1, 1])

        l1 = loss_uniform(seg_logits, seg_targets, cls_logits, cls_targets)
        l2 = loss_weighted(seg_logits, seg_targets, cls_logits, cls_targets)
        assert l1.item() != l2.item()
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_losses.py -v`
Expected: FAIL (ImportError)

**Step 3: Implement `src/losses.py`**

```python
"""Loss functions for cloud segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Differentiable Dice loss operating on logits."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C, H, W) raw predictions
            targets: (B, C, H, W) binary masks
        Returns:
            Scalar Dice loss averaged over batch and classes
        """
        probs = torch.sigmoid(logits)
        # Flatten spatial dims
        probs = probs.flatten(2)    # (B, C, H*W)
        targets = targets.flatten(2)

        intersection = (probs * targets).sum(dim=2)
        union = probs.sum(dim=2) + targets.sum(dim=2)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CloudSegmentationLoss(nn.Module):
    """Multi-task loss: segmentation (BCE + weighted Dice) + classification BCE."""

    def __init__(
        self,
        class_weights: list[float] | None = None,
        seg_weight: float = 1.0,
        cls_weight: float = 0.5,
    ):
        super().__init__()
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight
        self.dice_loss = DiceLoss()

        if class_weights is not None:
            self.register_buffer(
                "class_weights", torch.tensor(class_weights, dtype=torch.float32)
            )
        else:
            self.class_weights = None

    def forward(
        self,
        seg_logits: torch.Tensor,
        seg_targets: torch.Tensor,
        cls_logits: torch.Tensor,
        cls_targets: torch.Tensor,
    ) -> torch.Tensor:
        # --- Segmentation loss ---
        # Per-class BCE
        if self.class_weights is not None:
            # Reshape weights for broadcasting: (1, C, 1, 1)
            w = self.class_weights.view(1, -1, 1, 1)
            bce_seg = F.binary_cross_entropy_with_logits(
                seg_logits, seg_targets, weight=w
            )
        else:
            bce_seg = F.binary_cross_entropy_with_logits(seg_logits, seg_targets)

        dice_seg = self.dice_loss(seg_logits, seg_targets)
        seg_loss = bce_seg + dice_seg

        # --- Classification loss ---
        cls_loss = F.binary_cross_entropy_with_logits(cls_logits, cls_targets)

        return self.seg_weight * seg_loss + self.cls_weight * cls_loss
```

**Step 4: Run tests**

Run: `pytest tests/test_losses.py -v`
Expected: All 5 tests PASS

**Step 5: Commit**

```bash
git add src/losses.py tests/test_losses.py
git commit -m "feat: BCE + weighted Dice + classification multi-task loss

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 4: Metrics

**Files:**
- Create: `src/metrics.py`
- Create: `tests/test_metrics.py`

**Step 1: Write failing tests**

```python
# tests/test_metrics.py
import torch
import numpy as np
import pytest

from src.metrics import dice_coefficient, DiceMetric


class TestDiceCoefficient:
    def test_perfect_overlap(self):
        pred = torch.ones(4, 32, 32)
        target = torch.ones(4, 32, 32)
        dice = dice_coefficient(pred, target)
        assert abs(dice.item() - 1.0) < 1e-5

    def test_no_overlap(self):
        pred = torch.ones(4, 32, 32)
        target = torch.zeros(4, 32, 32)
        dice = dice_coefficient(pred, target)
        assert dice.item() < 0.01

    def test_both_empty(self):
        """Both empty should be treated as perfect (Dice=1)."""
        pred = torch.zeros(4, 32, 32)
        target = torch.zeros(4, 32, 32)
        dice = dice_coefficient(pred, target)
        assert abs(dice.item() - 1.0) < 1e-5


class TestDiceMetric:
    def test_accumulation(self):
        metric = DiceMetric(num_classes=4)
        pred1 = torch.ones(2, 4, 32, 32)
        target1 = torch.ones(2, 4, 32, 32)
        metric.update(pred1, target1)
        result = metric.compute()
        assert "mean_dice" in result
        assert abs(result["mean_dice"] - 1.0) < 1e-5

    def test_per_class(self):
        metric = DiceMetric(num_classes=4)
        pred = torch.ones(2, 4, 32, 32)
        target = torch.ones(2, 4, 32, 32)
        metric.update(pred, target)
        result = metric.compute()
        for cls in ["Fish", "Flower", "Gravel", "Sugar"]:
            assert f"dice_{cls}" in result
```

**Step 2: Run tests — expect FAIL**

**Step 3: Implement `src/metrics.py`**

```python
"""Dice coefficient metric for cloud segmentation."""

import torch
from src.dataset import CLASSES


def dice_coefficient(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """Compute Dice coefficient for binary masks.

    Args:
        pred: (C, H, W) or (H, W) predicted probabilities or binary masks
        target: same shape, binary ground truth
        threshold: binarization threshold (applied if pred has values != 0/1)
        smooth: smoothing constant to avoid division by zero

    Returns:
        Scalar Dice coefficient. Both-empty → 1.0
    """
    pred_bin = (pred > threshold).float()
    target_f = target.float()

    # Check both-empty case
    if pred_bin.sum() == 0 and target_f.sum() == 0:
        return torch.tensor(1.0)

    intersection = (pred_bin * target_f).sum()
    return (2.0 * intersection + smooth) / (pred_bin.sum() + target_f.sum() + smooth)


class DiceMetric:
    """Accumulates per-class Dice scores over batches."""

    def __init__(self, num_classes: int = 4):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.dice_sums = [0.0] * self.num_classes
        self.counts = [0] * self.num_classes

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """Update with a batch.

        Args:
            preds: (B, C, H, W) sigmoid probabilities
            targets: (B, C, H, W) binary masks
        """
        B = preds.shape[0]
        for b in range(B):
            for c in range(self.num_classes):
                d = dice_coefficient(preds[b, c], targets[b, c])
                self.dice_sums[c] += d.item()
                self.counts[c] += 1

    def compute(self) -> dict[str, float]:
        result = {}
        dices = []
        for c in range(self.num_classes):
            d = self.dice_sums[c] / max(self.counts[c], 1)
            cls_name = CLASSES[c] if c < len(CLASSES) else f"class_{c}"
            result[f"dice_{cls_name}"] = d
            dices.append(d)
        result["mean_dice"] = sum(dices) / len(dices)
        return result
```

**Step 4: Run tests — expect PASS**

**Step 5: Commit**

```bash
git add src/metrics.py tests/test_metrics.py
git commit -m "feat: Dice coefficient metric with per-class tracking

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 5: Augmentation Pipeline

**Files:**
- Create: `src/augmentations.py`
- Create: `tests/test_augmentations.py`

**Step 1: Write failing tests**

```python
# tests/test_augmentations.py
import numpy as np
import pytest

from src.augmentations import get_transforms, ProgressiveAugmentation


class TestGetTransforms:
    def test_train_returns_callable(self):
        tfm = get_transforms(stage="warmup", image_size=(384, 576))
        assert callable(tfm)

    def test_valid_returns_callable(self):
        tfm = get_transforms(stage="valid", image_size=(384, 576))
        assert callable(tfm)

    def test_train_output_shapes(self):
        tfm = get_transforms(stage="warmup", image_size=(384, 576))
        image = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
        mask = np.random.randint(0, 2, (400, 600, 4), dtype=np.uint8)
        result = tfm(image=image, mask=mask)
        assert result["image"].shape == (384, 576, 3)
        assert result["mask"].shape == (384, 576, 4)

    def test_valid_is_deterministic(self):
        tfm = get_transforms(stage="valid", image_size=(384, 576))
        image = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
        mask = np.ones((400, 600, 4), dtype=np.uint8)
        r1 = tfm(image=image, mask=mask)
        r2 = tfm(image=image, mask=mask)
        np.testing.assert_array_equal(r1["image"], r2["image"])


class TestProgressiveAugmentation:
    def test_stage_selection(self):
        pa = ProgressiveAugmentation(image_size=(384, 576))
        assert pa.get_stage(epoch=1) == "warmup"
        assert pa.get_stage(epoch=5) == "warmup"
        assert pa.get_stage(epoch=15) == "moderate"
        assert pa.get_stage(epoch=30) == "heavy"

    def test_get_transforms_returns_callable(self):
        pa = ProgressiveAugmentation(image_size=(384, 576))
        tfm = pa.get_transforms(epoch=1)
        assert callable(tfm)
```

**Step 2: Run tests — expect FAIL**

**Step 3: Implement `src/augmentations.py`**

```python
"""Progressive augmentation pipeline for cloud segmentation."""

import albumentations as A


def get_transforms(
    stage: str = "warmup",
    image_size: tuple[int, int] = (384, 576),
) -> A.Compose:
    """Get augmentation transforms for a given training stage.

    Args:
        stage: one of 'warmup', 'moderate', 'heavy', 'valid'
        image_size: (H, W) target size
    """
    h, w = image_size

    if stage == "valid":
        return A.Compose([
            A.Resize(h, w),
        ])

    if stage == "warmup":
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
        ])

    if stage == "moderate":
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3
            ),
        ])

    if stage == "heavy":
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.5
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3
            ),
            A.CoarseDropout(
                max_holes=8, max_height=32, max_width=32, p=0.3
            ),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        ])

    raise ValueError(f"Unknown stage: {stage}")


class ProgressiveAugmentation:
    """Schedules augmentation stages based on current epoch."""

    def __init__(
        self,
        image_size: tuple[int, int] = (384, 576),
        warmup_until: int = 10,
        moderate_until: int = 25,
    ):
        self.image_size = image_size
        self.warmup_until = warmup_until
        self.moderate_until = moderate_until

    def get_stage(self, epoch: int) -> str:
        if epoch <= self.warmup_until:
            return "warmup"
        elif epoch <= self.moderate_until:
            return "moderate"
        else:
            return "heavy"

    def get_transforms(self, epoch: int) -> A.Compose:
        stage = self.get_stage(epoch)
        return get_transforms(stage=stage, image_size=self.image_size)
```

**Step 4: Run tests — expect PASS**

**Step 5: Commit**

```bash
git add src/augmentations.py tests/test_augmentations.py
git commit -m "feat: progressive augmentation pipeline (warmup → moderate → heavy)

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 6: ConvNeXt + UNet++ Model with Classification Head

**Files:**
- Create: `src/models/convnext_seg.py`
- Create: `tests/test_models.py`

**Step 1: Write failing tests**

```python
# tests/test_models.py
import torch
import pytest

from src.models.convnext_seg import ConvNeXtUNetPP


class TestConvNeXtUNetPP:
    @pytest.fixture
    def model(self):
        return ConvNeXtUNetPP(
            encoder_name="tu-convnext_small",
            num_classes=4,
            pretrained=False,
        )

    def test_output_shapes(self, model):
        x = torch.randn(2, 3, 384, 576)
        seg_logits, cls_logits = model(x)
        assert seg_logits.shape == (2, 4, 384, 576)
        assert cls_logits.shape == (2, 4)

    def test_seg_output_is_logits(self, model):
        """Output should be raw logits (not bounded 0-1)."""
        x = torch.randn(2, 3, 384, 576)
        seg_logits, _ = model(x)
        # Raw logits can be negative
        assert seg_logits.min() < 0 or seg_logits.max() > 1

    def test_cls_output_is_logits(self, model):
        x = torch.randn(2, 3, 384, 576)
        _, cls_logits = model(x)
        # Should be unbounded logits
        assert cls_logits.shape == (2, 4)
```

**Step 2: Run tests — expect FAIL**

**Step 3: Implement `src/models/convnext_seg.py`**

```python
"""ConvNeXt + UNet++ segmentation model with classification head."""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class ConvNeXtUNetPP(nn.Module):
    """ConvNeXt-Small encoder with UNet++ decoder and auxiliary classification head."""

    def __init__(
        self,
        encoder_name: str = "tu-convnext_small",
        num_classes: int = 4,
        pretrained: bool = True,
    ):
        super().__init__()
        encoder_weights = "imagenet" if pretrained else None

        self.seg_model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
        )

        # Classification head: GAP on deepest encoder features
        # Get encoder output channels from the model
        dummy = torch.randn(1, 3, 384, 576)
        with torch.no_grad():
            features = self.seg_model.encoder(dummy)
            encoder_channels = features[-1].shape[1]

        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(encoder_channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W) input images

        Returns:
            seg_logits: (B, num_classes, H, W) segmentation logits
            cls_logits: (B, num_classes) classification logits
        """
        features = self.seg_model.encoder(x)
        seg_logits = self.seg_model.decoder(*features)
        seg_logits = self.seg_model.segmentation_head(seg_logits)

        # Classification from deepest encoder features
        cls_logits = self.cls_head(features[-1])

        return seg_logits, cls_logits
```

**Step 4: Run tests — expect PASS**

**Step 5: Commit**

```bash
git add src/models/convnext_seg.py tests/test_models.py
git commit -m "feat: ConvNeXt-Small + UNet++ with classification head

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 7: SegFormer Model with Classification Head

**Files:**
- Create: `src/models/segformer_seg.py`
- Modify: `tests/test_models.py` (add tests)

**Step 1: Write failing tests (append to `tests/test_models.py`)**

```python
from src.models.segformer_seg import SegFormerSeg


class TestSegFormerSeg:
    @pytest.fixture
    def model(self):
        return SegFormerSeg(
            model_name="nvidia/segformer-b0-finetuned-ade-512-512",
            num_classes=4,
            image_size=(384, 576),
        )

    def test_output_shapes(self, model):
        x = torch.randn(2, 3, 384, 576)
        seg_logits, cls_logits = model(x)
        assert seg_logits.shape == (2, 4, 384, 576)
        assert cls_logits.shape == (2, 4)

    def test_seg_output_is_logits(self, model):
        x = torch.randn(2, 3, 384, 576)
        seg_logits, _ = model(x)
        assert seg_logits.shape[1] == 4
```

**Step 2: Run tests — expect FAIL**

**Step 3: Implement `src/models/segformer_seg.py`**

```python
"""SegFormer segmentation model with classification head."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerModel, SegformerConfig


class SegFormerSeg(nn.Module):
    """SegFormer with custom segmentation decoder and classification head."""

    def __init__(
        self,
        model_name: str = "nvidia/segformer-b3-finetuned-ade-512-512",
        num_classes: int = 4,
        image_size: tuple[int, int] = (384, 576),
    ):
        super().__init__()
        self.image_size = image_size

        self.encoder = SegformerModel.from_pretrained(model_name)
        config = self.encoder.config

        # MLP decoder: project all encoder stages to common dim, then fuse
        hidden_sizes = config.hidden_sizes  # e.g. [64, 128, 320, 512] for B3
        decoder_dim = 256

        self.linear_layers = nn.ModuleList([
            nn.Conv2d(hs, decoder_dim, kernel_size=1) for hs in hidden_sizes
        ])

        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * len(hidden_sizes), decoder_dim, kernel_size=1),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
        )

        self.seg_head = nn.Conv2d(decoder_dim, num_classes, kernel_size=1)

        # Classification head from deepest encoder features
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(hidden_sizes[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = self.image_size

        outputs = self.encoder(pixel_values=x, output_hidden_states=True)
        hidden_states = outputs.hidden_states[1:]  # skip initial embedding

        # Project and upsample all stages to 1/4 resolution
        target_h, target_w = h // 4, w // 4
        projected = []
        for i, (feat, linear) in enumerate(zip(hidden_states, self.linear_layers)):
            B, seq_len, C = feat.shape
            # Reshape from (B, seq_len, C) to spatial (B, C, h, w)
            feat_h = h // (2 ** (i + 2))  # SegFormer downsamples by 4, 8, 16, 32
            feat_w = w // (2 ** (i + 2))
            feat = feat.permute(0, 2, 1).reshape(B, C, feat_h, feat_w)
            feat = linear(feat)
            feat = F.interpolate(feat, size=(target_h, target_w), mode="bilinear", align_corners=False)
            projected.append(feat)

        fused = self.fuse(torch.cat(projected, dim=1))
        seg_logits = self.seg_head(fused)
        seg_logits = F.interpolate(seg_logits, size=(h, w), mode="bilinear", align_corners=False)

        # Classification from deepest stage
        deepest = hidden_states[-1]
        B, seq_len, C = deepest.shape
        dh = h // 32
        dw = w // 32
        deepest = deepest.permute(0, 2, 1).reshape(B, C, dh, dw)
        cls_logits = self.cls_head(deepest)

        return seg_logits, cls_logits
```

**Step 4: Run tests — expect PASS**

**Step 5: Commit**

```bash
git add src/models/segformer_seg.py tests/test_models.py
git commit -m "feat: SegFormer-B3 with custom decoder and classification head

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 8: PyTorch Lightning Module

**Files:**
- Create: `src/lightning_module.py`
- Create: `tests/test_lightning_module.py`

**Step 1: Write failing tests**

```python
# tests/test_lightning_module.py
import torch
import pytest

from src.lightning_module import CloudSegModule


class TestCloudSegModule:
    @pytest.fixture
    def module(self):
        return CloudSegModule(
            model_type="convnext",
            encoder_name="tu-convnext_small",
            pretrained=False,
            lr=1e-4,
        )

    def test_forward(self, module):
        batch = {
            "image": torch.randn(2, 3, 384, 576),
            "mask": torch.randint(0, 2, (2, 4, 384, 576)).float(),
            "label": torch.randint(0, 2, (2, 4)).float(),
        }
        loss = module.training_step(batch, 0)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_configure_optimizers(self, module):
        result = module.configure_optimizers()
        assert "optimizer" in result
        assert "lr_scheduler" in result
```

**Step 2: Run tests — expect FAIL**

**Step 3: Implement `src/lightning_module.py`**

```python
"""PyTorch Lightning module for cloud segmentation training."""

import pytorch_lightning as pl
import torch

from src.losses import CloudSegmentationLoss
from src.metrics import DiceMetric
from src.models.convnext_seg import ConvNeXtUNetPP


class CloudSegModule(pl.LightningModule):
    """Lightning module wrapping segmentation models with multi-task training."""

    def __init__(
        self,
        model_type: str = "convnext",
        encoder_name: str = "tu-convnext_small",
        segformer_name: str = "nvidia/segformer-b3-finetuned-ade-512-512",
        num_classes: int = 4,
        pretrained: bool = True,
        image_size: tuple[int, int] = (384, 576),
        lr: float = 1e-4,
        decoder_lr_factor: float = 10.0,
        weight_decay: float = 1e-2,
        class_weights: list[float] | None = None,
        seg_weight: float = 1.0,
        cls_weight: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()

        if model_type == "convnext":
            self.model = ConvNeXtUNetPP(
                encoder_name=encoder_name,
                num_classes=num_classes,
                pretrained=pretrained,
            )
        elif model_type == "segformer":
            from src.models.segformer_seg import SegFormerSeg
            self.model = SegFormerSeg(
                model_name=segformer_name,
                num_classes=num_classes,
                image_size=image_size,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.loss_fn = CloudSegmentationLoss(
            class_weights=class_weights,
            seg_weight=seg_weight,
            cls_weight=cls_weight,
        )
        self.val_dice = DiceMetric(num_classes=num_classes)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        seg_logits, cls_logits = self.model(batch["image"])
        loss = self.loss_fn(seg_logits, batch["mask"], cls_logits, batch["label"])
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        seg_logits, cls_logits = self.model(batch["image"])
        loss = self.loss_fn(seg_logits, batch["mask"], cls_logits, batch["label"])
        self.log("val_loss", loss, prog_bar=True)

        # Update Dice metric
        seg_probs = torch.sigmoid(seg_logits)
        self.val_dice.update(seg_probs, batch["mask"])
        return loss

    def on_validation_epoch_end(self):
        metrics = self.val_dice.compute()
        for k, v in metrics.items():
            self.log(f"val_{k}", v, prog_bar=(k == "mean_dice"))
        self.val_dice.reset()

    def configure_optimizers(self):
        # Differential learning rates: encoder lower, decoder/heads higher
        encoder_params = []
        decoder_params = []

        for name, param in self.model.named_parameters():
            if "encoder" in name or "seg_model.encoder" in name:
                encoder_params.append(param)
            else:
                decoder_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": encoder_params, "lr": self.hparams.lr},
            {"params": decoder_params, "lr": self.hparams.lr * self.hparams.decoder_lr_factor},
        ], weight_decay=self.hparams.weight_decay)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
```

**Step 4: Run tests — expect PASS**

**Step 5: Commit**

```bash
git add src/lightning_module.py tests/test_lightning_module.py
git commit -m "feat: Lightning training module with multi-task loss and differential LR

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 9: Fold Generation Script

**Files:**
- Create: `scripts/make_folds.py`

**Step 1: Implement `scripts/make_folds.py`**

```python
"""Generate stratified k-fold splits for multi-label cloud segmentation."""

import argparse
from pathlib import Path

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from src.dataset import CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="understanding_cloud_organization",
    )
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="data/folds.csv")
    args = parser.parse_args()

    train_csv = Path(args.data_dir) / "train.csv"
    df = pd.read_csv(train_csv)

    # Pivot: one row per image, columns = class presence (0/1)
    df["image_id"] = df["Image_Label"].apply(lambda x: x.rsplit("_", 1)[0])
    df["class_name"] = df["Image_Label"].apply(lambda x: x.rsplit("_", 1)[1])
    df["has_mask"] = df["EncodedPixels"].notna().astype(int)

    pivot = df.pivot_table(
        index="image_id", columns="class_name", values="has_mask", fill_value=0
    ).reset_index()

    # Multi-label stratified k-fold
    X = pivot["image_id"].values
    y = pivot[CLASSES].values

    mskf = MultilabelStratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    pivot["fold"] = -1
    for fold, (_, val_idx) in enumerate(mskf.split(X, y)):
        pivot.loc[val_idx, "fold"] = fold

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pivot[["image_id", "fold"]].to_csv(output_path, index=False)
    print(f"Saved {len(pivot)} images with {args.n_folds} folds to {output_path}")

    # Print class distribution per fold
    for fold in range(args.n_folds):
        fold_mask = pivot["fold"] == fold
        print(f"\nFold {fold} ({fold_mask.sum()} images):")
        for cls in CLASSES:
            count = pivot.loc[fold_mask, cls].sum()
            print(f"  {cls}: {count} ({count / fold_mask.sum() * 100:.1f}%)")


if __name__ == "__main__":
    main()
```

**Step 2: Run it**

Run: `python scripts/make_folds.py`
Expected: Creates `data/folds.csv` with columns `image_id,fold`

**Step 3: Commit**

```bash
git add scripts/make_folds.py data/folds.csv
git commit -m "feat: multi-label stratified 5-fold split generation

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 10: Training Script

**Files:**
- Create: `scripts/train.py`
- Create: `configs/convnext_unetpp.yaml`
- Create: `configs/segformer.yaml`

**Step 1: Create config files**

```yaml
# configs/convnext_unetpp.yaml
model:
  type: convnext
  encoder_name: tu-convnext_small
  num_classes: 4
  pretrained: true

data:
  image_size: [384, 576]
  batch_size: 8
  num_workers: 4
  data_dir: understanding_cloud_organization
  folds_csv: data/folds.csv

training:
  epochs: 40
  lr: 1.0e-4
  decoder_lr_factor: 10.0
  weight_decay: 1.0e-2
  class_weights: null  # compute from data
  seg_weight: 1.0
  cls_weight: 0.5
  precision: 16-mixed
  accumulate_grad_batches: 1
  patience: 7

augmentation:
  warmup_until: 10
  moderate_until: 25
```

```yaml
# configs/segformer.yaml
model:
  type: segformer
  segformer_name: nvidia/segformer-b3-finetuned-ade-512-512
  num_classes: 4
  pretrained: true

data:
  image_size: [384, 576]
  batch_size: 8
  num_workers: 4
  data_dir: understanding_cloud_organization
  folds_csv: data/folds.csv

training:
  epochs: 40
  lr: 1.0e-4
  decoder_lr_factor: 10.0
  weight_decay: 1.0e-2
  class_weights: null
  seg_weight: 1.0
  cls_weight: 0.5
  precision: 16-mixed
  accumulate_grad_batches: 1
  patience: 7

augmentation:
  warmup_until: 10
  moderate_until: 25
```

**Step 2: Implement `scripts/train.py`**

```python
"""Training entry point for cloud segmentation."""

import argparse
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import yaml
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    StochasticWeightAveraging,
)
from torch.utils.data import DataLoader

from src.augmentations import ProgressiveAugmentation, get_transforms
from src.dataset import CloudDataset
from src.lightning_module import CloudSegModule


class AugmentationCallback(pl.Callback):
    """Updates dataset augmentations at the start of each epoch."""

    def __init__(self, train_dataset: CloudDataset, prog_aug: ProgressiveAugmentation):
        self.train_dataset = train_dataset
        self.prog_aug = prog_aug

    def on_train_epoch_start(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        self.train_dataset.transforms = self.prog_aug.get_transforms(epoch)
        stage = self.prog_aug.get_stage(epoch)
        pl_module.log("aug_stage", {"warmup": 0, "moderate": 1, "heavy": 2}[stage])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Load data
    data_dir = cfg["data"]["data_dir"]
    train_csv = pd.read_csv(Path(data_dir) / "train.csv")
    folds_df = pd.read_csv(cfg["data"]["folds_csv"])

    # Split by fold
    val_images = set(folds_df[folds_df["fold"] == args.fold]["image_id"])
    train_csv["image_id"] = train_csv["Image_Label"].apply(lambda x: x.rsplit("_", 1)[0])
    train_df = train_csv[~train_csv["image_id"].isin(val_images)].copy()
    val_df = train_csv[train_csv["image_id"].isin(val_images)].copy()

    image_size = tuple(cfg["data"]["image_size"])
    img_dir = f"{data_dir}/train_images"

    # Datasets
    val_transforms = get_transforms(stage="valid", image_size=image_size)
    train_ds = CloudDataset(train_df, img_dir, image_size=image_size, transforms=None)
    val_ds = CloudDataset(val_df, img_dir, image_size=image_size, transforms=val_transforms)

    # Progressive augmentation
    prog_aug = ProgressiveAugmentation(
        image_size=image_size,
        warmup_until=cfg["augmentation"]["warmup_until"],
        moderate_until=cfg["augmentation"]["moderate_until"],
    )

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    # Model
    epochs = args.epochs or cfg["training"]["epochs"]
    module = CloudSegModule(
        model_type=cfg["model"]["type"],
        encoder_name=cfg["model"].get("encoder_name", "tu-convnext_small"),
        segformer_name=cfg["model"].get("segformer_name", ""),
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
        image_size=image_size,
        lr=cfg["training"]["lr"],
        decoder_lr_factor=cfg["training"]["decoder_lr_factor"],
        weight_decay=cfg["training"]["weight_decay"],
        class_weights=cfg["training"].get("class_weights"),
        seg_weight=cfg["training"]["seg_weight"],
        cls_weight=cfg["training"]["cls_weight"],
    )

    # Callbacks
    model_name = cfg["model"]["type"]
    callbacks = [
        ModelCheckpoint(
            dirpath=f"checkpoints/{model_name}_fold{args.fold}",
            filename="{epoch}-{val_mean_dice:.4f}",
            monitor="val_mean_dice",
            mode="max",
            save_top_k=3,
        ),
        EarlyStopping(
            monitor="val_mean_dice",
            mode="max",
            patience=cfg["training"]["patience"],
        ),
        LearningRateMonitor(logging_interval="epoch"),
        AugmentationCallback(train_ds, prog_aug),
        StochasticWeightAveraging(swa_lrs=cfg["training"]["lr"] * 0.1, swa_epoch_start=0.8),
    ]

    # Trainer
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        precision=cfg["training"]["precision"],
        accumulate_grad_batches=cfg["training"]["accumulate_grad_batches"],
        callbacks=callbacks,
        fast_dev_run=args.fast_dev_run,
        log_every_n_steps=10,
    )

    trainer.fit(module, train_loader, val_loader)


if __name__ == "__main__":
    main()
```

**Step 3: Verify local smoke test**

Run: `python scripts/train.py --config configs/convnext_unetpp.yaml --fold 0 --fast_dev_run`
Expected: Runs 1 batch of train + val without errors

**Step 4: Commit**

```bash
git add scripts/train.py configs/convnext_unetpp.yaml configs/segformer.yaml
git commit -m "feat: training script with configs, progressive aug, SWA, checkpointing

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 11: Post-Processing & Ensemble

**Files:**
- Create: `src/postprocessing.py`
- Create: `src/models/ensemble.py`
- Create: `tests/test_postprocessing.py`

**Step 1: Write failing tests**

```python
# tests/test_postprocessing.py
import torch
import numpy as np
import pytest

from src.postprocessing import apply_classification_gate, apply_min_size, optimize_thresholds


class TestClassificationGate:
    def test_gate_removes_low_confidence(self):
        seg_probs = torch.ones(4, 32, 32) * 0.8
        cls_probs = torch.tensor([0.9, 0.1, 0.8, 0.05])
        cls_threshold = [0.5, 0.5, 0.5, 0.5]
        result = apply_classification_gate(seg_probs, cls_probs, cls_threshold)
        assert result[0].sum() > 0   # Fish kept (0.9 > 0.5)
        assert result[1].sum() == 0  # Flower removed (0.1 < 0.5)
        assert result[2].sum() > 0   # Gravel kept
        assert result[3].sum() == 0  # Sugar removed (0.05 < 0.5)


class TestMinSize:
    def test_removes_small_masks(self):
        mask = torch.zeros(32, 32)
        mask[0:2, 0:2] = 1  # 4 pixels
        result = apply_min_size(mask, min_size=10)
        assert result.sum() == 0  # removed (4 < 10)

    def test_keeps_large_masks(self):
        mask = torch.zeros(32, 32)
        mask[0:10, 0:10] = 1  # 100 pixels
        result = apply_min_size(mask, min_size=10)
        assert result.sum() == 100
```

**Step 2: Run tests — expect FAIL**

**Step 3: Implement `src/postprocessing.py`**

```python
"""Post-processing: classification gating, threshold tuning, min-size filtering."""

import numpy as np
import torch
from src.dataset import CLASSES


def apply_classification_gate(
    seg_probs: torch.Tensor,
    cls_probs: torch.Tensor,
    cls_thresholds: list[float],
) -> torch.Tensor:
    """Zero out segmentation masks for classes below classification threshold.

    Args:
        seg_probs: (C, H, W) segmentation probabilities
        cls_probs: (C,) classification probabilities
        cls_thresholds: per-class classification thresholds

    Returns:
        Gated segmentation probabilities (C, H, W)
    """
    result = seg_probs.clone()
    for c in range(len(cls_thresholds)):
        if cls_probs[c] < cls_thresholds[c]:
            result[c] = 0
    return result


def apply_min_size(mask: torch.Tensor, min_size: int) -> torch.Tensor:
    """Remove mask if total area is below minimum size.

    Args:
        mask: (H, W) binary mask
        min_size: minimum number of pixels

    Returns:
        Filtered binary mask
    """
    if mask.sum() < min_size:
        return torch.zeros_like(mask)
    return mask


def optimize_thresholds(
    all_seg_probs: list[torch.Tensor],
    all_cls_probs: list[torch.Tensor],
    all_targets: list[torch.Tensor],
    seg_thresh_range: np.ndarray = np.arange(0.3, 0.8, 0.05),
    cls_thresh_range: np.ndarray = np.arange(0.3, 0.8, 0.05),
    min_size_range: np.ndarray = np.array([0, 2000, 5000, 10000, 15000, 20000]),
) -> dict:
    """Grid search for optimal per-class thresholds on validation set.

    Args:
        all_seg_probs: list of (C, H, W) seg probabilities
        all_cls_probs: list of (C,) cls probabilities
        all_targets: list of (C, H, W) binary ground truth masks

    Returns:
        Dict with optimal thresholds per class and achieved Dice
    """
    from src.metrics import dice_coefficient

    num_classes = all_seg_probs[0].shape[0]
    best = {}

    for c in range(num_classes):
        best_dice = -1
        best_params = {}

        for seg_t in seg_thresh_range:
            for cls_t in cls_thresh_range:
                for min_s in min_size_range:
                    dices = []
                    for seg_p, cls_p, target in zip(all_seg_probs, all_cls_probs, all_targets):
                        mask = seg_p[c].clone()
                        if cls_p[c] < cls_t:
                            mask = torch.zeros_like(mask)
                        else:
                            mask = (mask > seg_t).float()
                            mask = apply_min_size(mask, int(min_s))
                        d = dice_coefficient(mask, target[c])
                        dices.append(d.item())

                    mean_dice = np.mean(dices)
                    if mean_dice > best_dice:
                        best_dice = mean_dice
                        best_params = {
                            "seg_threshold": float(seg_t),
                            "cls_threshold": float(cls_t),
                            "min_size": int(min_s),
                            "dice": float(best_dice),
                        }

        cls_name = CLASSES[c] if c < len(CLASSES) else f"class_{c}"
        best[cls_name] = best_params

    return best
```

**Step 4: Implement `src/models/ensemble.py`**

```python
"""Ensemble inference for multiple models."""

import torch
import torch.nn.functional as F
from pathlib import Path

from src.models.convnext_seg import ConvNeXtUNetPP
from src.models.segformer_seg import SegFormerSeg


def load_model(checkpoint_path: str, model_type: str, **kwargs) -> torch.nn.Module:
    """Load a trained model from checkpoint."""
    from src.lightning_module import CloudSegModule

    module = CloudSegModule.load_from_checkpoint(checkpoint_path, map_location="cpu")
    module.eval()
    return module.model


def ensemble_predict(
    models: list[torch.nn.Module],
    image: torch.Tensor,
    tta: bool = True,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ensemble inference with optional TTA.

    Args:
        models: list of trained models
        image: (1, 3, H, W) input tensor
        tta: whether to use horizontal flip TTA
        device: device to run on

    Returns:
        seg_probs: (4, H, W) averaged segmentation probabilities
        cls_probs: (4,) averaged classification probabilities
    """
    all_seg = []
    all_cls = []

    image = image.to(device)

    for model in models:
        model = model.to(device)
        model.eval()

        with torch.no_grad():
            # Original
            seg_logits, cls_logits = model(image)
            seg_prob = torch.sigmoid(seg_logits)
            cls_prob = torch.sigmoid(cls_logits)

            if tta:
                # Horizontal flip
                flipped = torch.flip(image, dims=[-1])
                seg_f, cls_f = model(flipped)
                seg_prob_f = torch.sigmoid(seg_f)
                seg_prob_f = torch.flip(seg_prob_f, dims=[-1])
                cls_prob_f = torch.sigmoid(cls_f)

                seg_prob = (seg_prob + seg_prob_f) / 2
                cls_prob = (cls_prob + cls_prob_f) / 2

            all_seg.append(seg_prob)
            all_cls.append(cls_prob)

    # Average across models
    avg_seg = torch.stack(all_seg).mean(dim=0).squeeze(0)  # (4, H, W)
    avg_cls = torch.stack(all_cls).mean(dim=0).squeeze(0)  # (4,)

    return avg_seg, avg_cls
```

**Step 5: Run tests — expect PASS**

**Step 6: Commit**

```bash
git add src/postprocessing.py src/models/ensemble.py tests/test_postprocessing.py
git commit -m "feat: post-processing pipeline (classification gate, min-size, threshold tuning) + ensemble inference

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 12: Inference Script

**Files:**
- Create: `scripts/inference.py`

**Step 1: Implement `scripts/inference.py`**

```python
"""Generate submission CSV from trained model checkpoints."""

import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import CloudDataset, rle_encode, CLASSES
from src.augmentations import get_transforms
from src.models.ensemble import load_model, ensemble_predict
from src.postprocessing import apply_classification_gate, apply_min_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Paths to model checkpoints")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--thresholds", type=str, default=None, help="YAML file with optimized thresholds")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--output", type=str, default="submission.csv")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = tuple(cfg["data"]["image_size"])

    # Load models
    models = []
    for ckpt in args.checkpoints:
        model = load_model(ckpt, model_type=cfg["model"]["type"])
        models.append(model)
    print(f"Loaded {len(models)} models")

    # Load thresholds
    if args.thresholds:
        with open(args.thresholds) as f:
            thresholds = yaml.safe_load(f)
    else:
        # Defaults
        thresholds = {
            cls: {"seg_threshold": 0.5, "cls_threshold": 0.5, "min_size": 10000}
            for cls in CLASSES
        }

    # Test dataset
    data_dir = cfg["data"]["data_dir"]
    test_dir = f"{data_dir}/test_images"
    sample_sub = pd.read_csv(f"{data_dir}/sample_submission.csv")

    # Create a dummy df for test images
    test_images = sorted(Path(test_dir).glob("*.jpg"))
    rows = []
    for img_path in test_images:
        for cls in CLASSES:
            rows.append({"Image_Label": f"{img_path.name}_{cls}", "EncodedPixels": ""})
    test_df = pd.DataFrame(rows)

    transforms = get_transforms(stage="valid", image_size=image_size)
    test_ds = CloudDataset(test_df, test_dir, image_size=image_size, transforms=transforms)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)

    # Inference
    results = []
    for batch in tqdm(test_loader, desc="Inference"):
        image = batch["image"]
        img_id = batch["image_id"][0]

        seg_probs, cls_probs = ensemble_predict(models, image, tta=args.tta, device=device)

        # Post-process per class
        for c, cls_name in enumerate(CLASSES):
            t = thresholds[cls_name]
            mask = seg_probs[c].cpu()

            if cls_probs[c].item() < t["cls_threshold"]:
                rle = ""
            else:
                binary_mask = (mask > t["seg_threshold"]).float()
                binary_mask = apply_min_size(binary_mask, t["min_size"])
                # Resize back to original resolution for RLE encoding
                if binary_mask.sum() > 0:
                    import torch.nn.functional as F
                    binary_mask = F.interpolate(
                        binary_mask.unsqueeze(0).unsqueeze(0),
                        size=(1400, 2100),
                        mode="nearest",
                    ).squeeze()
                    rle = rle_encode(binary_mask.numpy().astype("uint8"))
                else:
                    rle = ""

            results.append({"Image_Label": f"{img_id}_{cls_name}", "EncodedPixels": rle})

    # Save submission
    sub_df = pd.DataFrame(results)
    sub_df.to_csv(args.output, index=False)
    print(f"Submission saved to {args.output} ({len(sub_df)} rows)")


if __name__ == "__main__":
    main()
```

**Step 2: Commit**

```bash
git add scripts/inference.py
git commit -m "feat: inference script with ensemble, TTA, threshold-based post-processing

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 13: EDA Notebook

**Files:**
- Create: `notebooks/01_eda.ipynb`

**Step 1: Create EDA notebook**

The notebook should cover:
1. Load `train.csv`, show class distribution (how many images have each class)
2. Visualize sample images with mask overlays for each class
3. Mask size distribution per class (histogram)
4. Co-occurrence matrix: how often do classes appear together
5. Image statistics: mean/std per channel (needed for normalization)
6. Class imbalance analysis → compute class weights for the loss function
7. Save figures to `docs/figures/`

Key cells:
- `from src.dataset import rle_decode, CLASSES` — reuse our utilities
- Plotly for interactive charts, matplotlib for static publication-quality figures
- Save class weights to `data/class_weights.json` for training configs

**Step 2: Run notebook locally**

Verify all cells execute. Save output figures.

**Step 3: Commit**

```bash
git add notebooks/01_eda.ipynb docs/figures/ data/class_weights.json
git commit -m "feat: EDA notebook — class distribution, mask analysis, class weights

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 14: Kaggle Training Notebooks

**Files:**
- Create: `notebooks/02_convnext_train.ipynb`
- Create: `notebooks/03_segformer_train.ipynb`

**Step 1: Create ConvNeXt Kaggle notebook**

Structure:
1. Install deps: `pip install segmentation-models-pytorch albumentations pytorch-lightning iterstrat timm`
2. Clone repo: `git clone` with identity setup (same pattern as jaguar/ARIEL projects)
3. `sys.path.insert(0, repo_path)`
4. Import from `src/`
5. Load data + folds
6. Train all 5 folds (or configurable subset)
7. Save checkpoints to Kaggle output

**Step 2: Create SegFormer Kaggle notebook (same structure, different config)**

**Step 3: Commit**

```bash
git add notebooks/02_convnext_train.ipynb notebooks/03_segformer_train.ipynb
git commit -m "feat: Kaggle training notebooks for ConvNeXt and SegFormer

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 15: Ensemble & Submission Notebook

**Files:**
- Create: `notebooks/04_ensemble_inference.ipynb`

**Step 1: Create ensemble notebook**

Structure:
1. Load all checkpoints (5 ConvNeXt folds + 5 SegFormer folds)
2. Run threshold optimization on validation predictions
3. Save optimized thresholds to YAML
4. Run ensemble inference on test set with TTA
5. Generate submission CSV
6. Sanity checks: verify submission format, show prediction samples

**Step 2: Commit**

```bash
git add notebooks/04_ensemble_inference.ipynb
git commit -m "feat: ensemble inference notebook with threshold optimization

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 16: Benchmark Comparison Notebook

**Files:**
- Create: `notebooks/05_benchmarks.ipynb`

**Step 1: Create benchmarks notebook**

Structure:
1. Load validation results from all experiments
2. Create comparison tables:
   - ConvNeXt vs SegFormer vs Ensemble (per-class + mean Dice)
   - Single model vs multi-task (with/without classification head)
   - Progressive aug vs fixed aug
3. Plot training curves side-by-side
4. Visualize per-class predictions from each model (where does CNN win? where does Transformer win?)
5. Compare against reported 2019 scores
6. Save all figures to `docs/figures/`

**Step 2: Commit**

```bash
git add notebooks/05_benchmarks.ipynb docs/figures/
git commit -m "feat: benchmark comparison notebook — CNN vs Transformer vs 2019 SOTA

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 17: README & GitHub Pages Documentation

**Files:**
- Create: `README.md`
- Create: `docs/index.md`
- Create: `docs/architecture.md`
- Create: `docs/benchmarks.md`

**Step 1: Create `README.md`**

Content:
- Project title + competition badge
- Problem description with sample image
- Our approach (brief)
- Results table (Dice scores)
- Quick start instructions
- Project structure
- Links to original winning solutions (with credit)
- Link to GitHub Pages writeup
- Author + acknowledgments

**Step 2: Create GitHub Pages docs**

- `docs/index.md`: Full writeup — competition context, our approach, results, conclusions
- `docs/architecture.md`: Model diagrams, multi-task design, ensemble strategy
- `docs/benchmarks.md`: Full benchmark tables, charts, per-class analysis

**Step 3: Commit**

```bash
git add README.md docs/
git commit -m "docs: README, GitHub Pages writeup with architecture and benchmarks

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## Task 18: GitHub Repository Setup & Push

**Step 1: Create public GitHub repo**

```bash
gh repo create cloud-segmentation-modern --public --description "Modern approach to Kaggle cloud segmentation (2019) — ConvNeXt + SegFormer ensemble beating original winners"
```

**Step 2: Add subtree remote (from Claude_projects root)**

```bash
cd "c:/Users/alexy/Documents/Claude_projects"
git remote add clouds https://github.com/Smooth-Cactus0/cloud-segmentation-modern.git
```

**Step 3: Push**

```bash
git push origin master
git subtree push --prefix="Kaggle competition/Clouds from Satellite Images" clouds master
```

**Step 4: Enable GitHub Pages on `docs/` folder**

---

## Summary of Tasks

| Task | Description | Dependencies |
|------|-------------|--------------|
| 1 | Project scaffolding & CLAUDE.md | None |
| 2 | Dataset & RLE utilities | Task 1 |
| 3 | Loss functions | Task 1 |
| 4 | Metrics | Task 2 (uses CLASSES) |
| 5 | Augmentation pipeline | Task 1 |
| 6 | ConvNeXt + UNet++ model | Task 1 |
| 7 | SegFormer model | Task 1 |
| 8 | Lightning training module | Tasks 3, 4, 6, 7 |
| 9 | Fold generation script | Task 2 |
| 10 | Training script + configs | Tasks 5, 8, 9 |
| 11 | Post-processing + ensemble | Tasks 4, 6, 7 |
| 12 | Inference script | Tasks 10, 11 |
| 13 | EDA notebook | Task 2 |
| 14 | Kaggle training notebooks | Task 10 |
| 15 | Ensemble & submission notebook | Tasks 11, 12 |
| 16 | Benchmark comparison notebook | Tasks 14, 15 |
| 17 | README & GitHub Pages | Task 16 |
| 18 | GitHub repo setup & push | Task 17 |

**Parallelizable groups:**
- Tasks 2-7 can be partially parallelized (2,3,5 are independent; 4 depends on 2; 6,7 depend on 1)
- Tasks 13 can run in parallel with 8-12
- Tasks 14-16 are sequential (each depends on prior training results)
