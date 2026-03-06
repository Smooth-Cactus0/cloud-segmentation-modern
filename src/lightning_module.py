"""PyTorch Lightning module for cloud segmentation training."""

from typing import Optional

import pytorch_lightning as pl
import torch

from src.losses import CloudSegmentationLoss
from src.metrics import DiceMetric
from src.models.convnext_seg import ConvNeXtUNetPP


class CloudSegModule(pl.LightningModule):
    """Lightning module wrapping segmentation models with multi-task training."""

    def __init__(
        self,
        model_type: str = "convnext",
        encoder_name: str = "tu-convnext_small",
        segformer_name: str = "nvidia/segformer-b3-finetuned-ade-512-512",
        num_classes: int = 4,
        pretrained: bool = True,
        image_size: tuple[int, int] = (384, 576),
        lr: float = 1e-4,
        decoder_lr_factor: float = 10.0,
        weight_decay: float = 1e-2,
        class_weights: Optional[list[float]] = None,
        seg_weight: float = 1.0,
        cls_weight: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()

        if model_type == "convnext":
            self.model = ConvNeXtUNetPP(
                encoder_name=encoder_name,
                num_classes=num_classes,
                pretrained=pretrained,
            )
        elif model_type == "segformer":
            from src.models.segformer_seg import SegFormerSeg

            self.model = SegFormerSeg(
                model_name=segformer_name,
                num_classes=num_classes,
                image_size=image_size,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.loss_fn = CloudSegmentationLoss(
            class_weights=class_weights,
            seg_weight=seg_weight,
            cls_weight=cls_weight,
        )
        self.val_dice = DiceMetric(num_classes=num_classes)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        seg_logits, cls_logits = self.model(batch["image"])
        loss = self.loss_fn(seg_logits, batch["mask"], cls_logits, batch["label"])
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        seg_logits, cls_logits = self.model(batch["image"])
        loss = self.loss_fn(seg_logits, batch["mask"], cls_logits, batch["label"])
        self.log("val_loss", loss, prog_bar=True)
        seg_probs = torch.sigmoid(seg_logits)
        self.val_dice.update(seg_probs, batch["mask"])
        return loss

    def on_validation_epoch_end(self):
        metrics = self.val_dice.compute()
        for k, v in metrics.items():
            self.log(f"val_{k}", v, prog_bar=(k == "mean_dice"))
        self.val_dice.reset()

    def configure_optimizers(self):
        encoder_params = []
        decoder_params = []
        for name, param in self.model.named_parameters():
            if "encoder" in name or "seg_model.encoder" in name:
                encoder_params.append(param)
            else:
                decoder_params.append(param)

        optimizer = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": self.hparams.lr},
                {
                    "params": decoder_params,
                    "lr": self.hparams.lr * self.hparams.decoder_lr_factor,
                },
            ],
            weight_decay=self.hparams.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
