"""Post-processing: classification gating, threshold tuning, min-size filtering."""

import numpy as np
import torch
from src.dataset import CLASSES


def apply_classification_gate(
    seg_probs: torch.Tensor,
    cls_probs: torch.Tensor,
    cls_thresholds: list[float],
) -> torch.Tensor:
    """Zero out segmentation masks for classes below classification threshold."""
    result = seg_probs.clone()
    for c in range(len(cls_thresholds)):
        if cls_probs[c] < cls_thresholds[c]:
            result[c] = 0
    return result


def apply_min_size(mask: torch.Tensor, min_size: int) -> torch.Tensor:
    """Remove mask if total area is below minimum size."""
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
    """Grid search for optimal per-class thresholds on validation set."""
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
