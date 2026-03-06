"""ConvNeXt + UNet++ segmentation model with classification head."""

import torch
import torch.nn as nn
import timm
from segmentation_models_pytorch.decoders.unetplusplus.decoder import UnetPlusPlusDecoder
from segmentation_models_pytorch.base.heads import SegmentationHead


class ConvNeXtUNetPP(nn.Module):
    """ConvNeXt-Small encoder with UNet++ decoder and auxiliary classification head.

    Uses timm's ConvNeXt-Small as encoder with a lightweight stem convolution
    to produce a 2x-downsampled skip connection (ConvNeXt's patch stem does 4x,
    so a bridge is needed for UNet++ to reconstruct full resolution).

    Feature pyramid:
        - 1x: input image (3 channels)
        - 2x: stem conv (stem_channels)
        - 4x: ConvNeXt stage 0 (96 channels)
        - 8x: ConvNeXt stage 1 (192 channels)
        - 16x: ConvNeXt stage 2 (384 channels)
        - 32x: ConvNeXt stage 3 (768 channels)
    """

    def __init__(
        self,
        encoder_name: str = "tu-convnext_small",
        num_classes: int = 4,
        pretrained: bool = True,
    ):
        super().__init__()

        # Extract the timm model name from the smp-style encoder name
        timm_name = encoder_name.replace("tu-", "")

        # Build timm encoder with multi-scale feature extraction
        self.encoder = timm.create_model(
            timm_name,
            features_only=True,
            pretrained=pretrained,
        )

        # Determine encoder output channels from timm's feature_info
        self.encoder_channels = [fi["num_chs"] for fi in self.encoder.feature_info]
        # e.g. [96, 192, 384, 768] for convnext_small

        # Stem conv: produces 2x-downsampled feature map to bridge
        # the gap between input (1x) and ConvNeXt stage 0 (4x)
        stem_channels = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        # Full encoder channel list: [input, stem, stage0, stage1, stage2, stage3]
        full_encoder_channels = [3, stem_channels] + self.encoder_channels

        # UNet++ decoder
        decoder_channels = (256, 128, 64, 32, 16)
        self.decoder = UnetPlusPlusDecoder(
            encoder_channels=full_encoder_channels,
            decoder_channels=decoder_channels,
            n_blocks=5,
        )

        # Segmentation head
        self.seg_head = SegmentationHead(
            in_channels=decoder_channels[-1],
            out_channels=num_classes,
            kernel_size=3,
        )

        # Classification head: GAP on deepest encoder features
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(self.encoder_channels[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Build multi-scale feature pyramid
        stem_feat = self.stem(x)
        encoder_feats = self.encoder(x)
        features = [x, stem_feat] + encoder_feats

        # Decode segmentation
        decoder_out = self.decoder(features)
        seg_logits = self.seg_head(decoder_out)

        # Classification from deepest encoder features
        cls_logits = self.cls_head(encoder_feats[-1])

        return seg_logits, cls_logits
