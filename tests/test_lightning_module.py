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
