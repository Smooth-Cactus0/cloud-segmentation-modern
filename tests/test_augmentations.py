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
