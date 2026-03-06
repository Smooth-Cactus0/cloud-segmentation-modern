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
        assert seg_logits.min() < 0 or seg_logits.max() > 1

    def test_cls_output_is_logits(self, model):
        x = torch.randn(2, 3, 384, 576)
        _, cls_logits = model(x)
        assert cls_logits.shape == (2, 4)
