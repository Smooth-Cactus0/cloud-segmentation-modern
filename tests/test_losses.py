import torch
import pytest

from src.losses import DiceLoss, CloudSegmentationLoss


class TestDiceLoss:
    def test_perfect_prediction(self):
        """Perfect overlap should give loss near 0."""
        pred = torch.ones(2, 4, 32, 32) * 10  # logits (high positive = confident 1)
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
        seg_targets[:, 0, :, :] = 1
        cls_logits = torch.randn(2, 4)
        cls_targets = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]]).float()

        loss_uniform = CloudSegmentationLoss(class_weights=[1, 1, 1, 1])
        loss_weighted = CloudSegmentationLoss(class_weights=[2, 1, 1, 1])

        l1 = loss_uniform(seg_logits, seg_targets, cls_logits, cls_targets)
        l2 = loss_weighted(seg_logits, seg_targets, cls_logits, cls_targets)
        assert l1.item() != l2.item()
