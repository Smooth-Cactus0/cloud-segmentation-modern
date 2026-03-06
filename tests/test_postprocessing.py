import torch
import numpy as np
import pytest

from src.postprocessing import apply_classification_gate, apply_min_size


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
        assert result.sum() == 0

    def test_keeps_large_masks(self):
        mask = torch.zeros(32, 32)
        mask[0:10, 0:10] = 1  # 100 pixels
        result = apply_min_size(mask, min_size=10)
        assert result.sum() == 100
