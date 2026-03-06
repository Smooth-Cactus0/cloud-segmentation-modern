"""Dataset and RLE utilities for cloud segmentation."""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CLASSES = ["Fish", "Flower", "Gravel", "Sugar"]


def rle_decode(rle_string: str, shape: tuple[int, int]) -> np.ndarray:
    """Decode run-length encoded string to binary mask.

    Args:
        rle_string: RLE string (space-separated start/length pairs, 1-indexed, column-major)
        shape: (height, width) of the output mask

    Returns:
        Binary mask of shape (height, width), dtype uint8
    """
    h, w = shape
    mask = np.zeros(h * w, dtype=np.uint8)

    if not isinstance(rle_string, str) or rle_string.strip() == "":
        return mask.reshape(h, w, order="F")

    parts = list(map(int, rle_string.split()))
    starts = parts[0::2]
    lengths = parts[1::2]

    for start, length in zip(starts, lengths):
        start -= 1
        mask[start : start + length] = 1

    return mask.reshape(h, w, order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode binary mask to run-length encoded string.

    Args:
        mask: Binary mask of shape (height, width), dtype uint8

    Returns:
        RLE string (1-indexed, column-major)
    """
    pixels = mask.flatten(order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    transitions = np.where(pixels[1:] != pixels[:-1])[0]
    if len(transitions) == 0:
        return ""
    starts = transitions[0::2] + 1  # 1-indexed
    ends = transitions[1::2]
    lengths = ends - starts + 1
    parts = []
    for s, l in zip(starts, lengths):
        parts.append(str(s))
        parts.append(str(l))
    return " ".join(parts)


class CloudDataset(Dataset):
    """Dataset for cloud segmentation with multi-task labels."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        image_size: tuple[int, int] = (384, 576),
        transforms=None,
    ):
        self.df = df
        self.image_dir = image_dir
        self.image_size = image_size
        self.transforms = transforms

        self.image_ids = df["Image_Label"].apply(lambda x: x.rsplit("_", 1)[0]).unique()

        self.labels = {}
        for _, row in df.iterrows():
            parts = row["Image_Label"].rsplit("_", 1)
            img_id, cls_name = parts[0], parts[1]
            if img_id not in self.labels:
                self.labels[img_id] = {}
            rle = row["EncodedPixels"]
            self.labels[img_id][cls_name] = rle if isinstance(rle, str) else ""

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> dict:
        img_id = self.image_ids[idx]

        img_path = f"{self.image_dir}/{img_id}"
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]

        masks = []
        for cls in CLASSES:
            rle = self.labels.get(img_id, {}).get(cls, "")
            mask = rle_decode(rle, shape=(orig_h, orig_w))
            masks.append(mask)
        mask = np.stack(masks, axis=-1)

        h, w = self.image_size
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        if mask.ndim == 2:
            mask = mask[:, :, np.newaxis]

        if self.transforms is not None:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).permute(2, 0, 1).float()

        label = (mask.sum(dim=(1, 2)) > 0).float()

        return {"image": image, "mask": mask, "label": label, "image_id": img_id}
