"""SegFormer segmentation model with classification head."""

import importlib.util
import sys

# Prevent broken tensorflow import from crashing transformers loading.
# The TF/numpy incompatibility on this system causes an ImportError;
# patching find_spec makes transformers think TF is simply not installed.
_original_find_spec = importlib.util.find_spec


def _patched_find_spec(name, *args, **kwargs):
    if name == "tensorflow" or name.startswith("tensorflow."):
        return None
    return _original_find_spec(name, *args, **kwargs)


importlib.util.find_spec = _patched_find_spec

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerModel


class SegFormerSeg(nn.Module):
    """SegFormer with custom segmentation decoder and classification head.

    Uses a pretrained SegFormer encoder with an MLP-style decoder that
    projects all encoder stages to a common dimension and fuses them.
    A separate classification head operates on the deepest encoder features.

    In transformers >= 4.x, SegformerModel.forward(output_hidden_states=True)
    returns hidden_states as a tuple of (B, C, H_i, W_i) tensors — one per
    encoder stage (4 total for all SegFormer variants).  Spatial resolutions
    are H/4, H/8, H/16, H/32 for stages 0-3 respectively.
    """

    def __init__(
        self,
        model_name: str = "nvidia/segformer-b3-finetuned-ade-512-512",
        num_classes: int = 4,
        image_size: tuple[int, int] = (384, 576),
    ):
        super().__init__()
        self.image_size = image_size

        self.encoder = SegformerModel.from_pretrained(model_name)
        config = self.encoder.config

        # hidden_sizes: e.g. [32, 64, 160, 256] for B0, [64, 128, 320, 512] for B3
        hidden_sizes = config.hidden_sizes
        decoder_dim = 256

        # MLP decoder: project each encoder stage to a common dimension
        self.linear_layers = nn.ModuleList(
            [nn.Conv2d(hs, decoder_dim, kernel_size=1) for hs in hidden_sizes]
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * len(hidden_sizes), decoder_dim, kernel_size=1),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
        )

        self.seg_head = nn.Conv2d(decoder_dim, num_classes, kernel_size=1)

        # Classification head from deepest encoder features
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(hidden_sizes[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = self.image_size

        outputs = self.encoder(pixel_values=x, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple of (B, C, H_i, W_i)

        # Project and upsample all stages to 1/4 resolution
        target_h, target_w = h // 4, w // 4
        projected = []
        for feat, linear in zip(hidden_states, self.linear_layers):
            # feat is (B, C, H_i, W_i) in modern transformers
            feat = linear(feat)
            feat = F.interpolate(
                feat, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
            projected.append(feat)

        fused = self.fuse(torch.cat(projected, dim=1))
        seg_logits = self.seg_head(fused)
        seg_logits = F.interpolate(
            seg_logits, size=(h, w), mode="bilinear", align_corners=False
        )

        # Classification from deepest stage
        deepest = hidden_states[-1]  # (B, C, H/32, W/32)
        cls_logits = self.cls_head(deepest)

        return seg_logits, cls_logits
