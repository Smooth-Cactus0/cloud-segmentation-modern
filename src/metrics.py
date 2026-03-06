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
        threshold: binarization threshold
        smooth: smoothing constant

    Returns:
        Scalar Dice coefficient. Both-empty -> 1.0
    """
    pred_bin = (pred > threshold).float()
    target_f = target.float()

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
        """Update with a batch. preds: (B,C,H,W) probs, targets: (B,C,H,W) binary."""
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
