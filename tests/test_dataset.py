import numpy as np
import pandas as pd
import pytest

from src.dataset import rle_decode, rle_encode, CloudDataset


class TestRLE:
    def test_rle_decode_simple(self):
        """Decode a known RLE string to a mask."""
        rle = "1 3"
        mask = rle_decode(rle, shape=(4, 4))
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
        fake_img = np.random.randint(0, 255, (32, 48, 3), dtype=np.uint8)
        import cv2
        cv2.imwrite(str(img_dir / "test001.jpg"), fake_img)

        df = pd.DataFrame({
            "Image_Label": [
                "test001.jpg_Fish", "test001.jpg_Flower",
                "test001.jpg_Gravel", "test001.jpg_Sugar",
            ],
            "EncodedPixels": [
                "1 100", "",
                "200 50", "500 30",
            ],
        })
        return df, str(img_dir)

    def test_dataset_length(self, sample_df):
        df, img_dir = sample_df
        ds = CloudDataset(df, img_dir, image_size=(384, 576), transforms=None)
        assert len(ds) == 1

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
        assert sample["label"][0] == 1.0  # Fish has mask
        assert sample["label"][1] == 0.0  # Flower empty
        assert sample["label"][2] == 1.0  # Gravel has mask
        assert sample["label"][3] == 1.0  # Sugar has mask
