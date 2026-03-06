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
        probs = torch.sigmoid(logits)
        probs = probs.flatten(2)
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
        if self.class_weights is not None:
            w = self.class_weights.view(1, -1, 1, 1)
            bce_seg = F.binary_cross_entropy_with_logits(
                seg_logits, seg_targets, weight=w
            )
        else:
            bce_seg = F.binary_cross_entropy_with_logits(seg_logits, seg_targets)

        dice_seg = self.dice_loss(seg_logits, seg_targets)
        seg_loss = bce_seg + dice_seg

        cls_loss = F.binary_cross_entropy_with_logits(cls_logits, cls_targets)

        return self.seg_weight * seg_loss + self.cls_weight * cls_loss
