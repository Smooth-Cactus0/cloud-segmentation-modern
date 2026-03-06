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
