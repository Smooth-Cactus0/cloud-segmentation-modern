"""Training entry point for cloud segmentation."""

import argparse
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
import yaml
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    StochasticWeightAveraging,
)
from torch.utils.data import DataLoader

from src.augmentations import ProgressiveAugmentation, get_transforms
from src.dataset import CloudDataset
from src.lightning_module import CloudSegModule


class AugmentationCallback(pl.Callback):
    """Updates dataset augmentations at the start of each epoch."""

    def __init__(self, train_dataset: CloudDataset, prog_aug: ProgressiveAugmentation):
        self.train_dataset = train_dataset
        self.prog_aug = prog_aug

    def on_train_epoch_start(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        self.train_dataset.transforms = self.prog_aug.get_transforms(epoch)
        stage = self.prog_aug.get_stage(epoch)
        pl_module.log("aug_stage", {"warmup": 0, "moderate": 1, "heavy": 2}[stage])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--fast_dev_run", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Load data
    data_dir = cfg["data"]["data_dir"]
    train_csv = pd.read_csv(Path(data_dir) / "train.csv")
    folds_df = pd.read_csv(cfg["data"]["folds_csv"])

    # Split by fold
    val_images = set(folds_df[folds_df["fold"] == args.fold]["image_id"])
    train_csv["image_id"] = train_csv["Image_Label"].apply(lambda x: x.rsplit("_", 1)[0])
    train_df = train_csv[~train_csv["image_id"].isin(val_images)].copy()
    val_df = train_csv[train_csv["image_id"].isin(val_images)].copy()

    image_size = tuple(cfg["data"]["image_size"])
    img_dir = f"{data_dir}/train_images"

    # Datasets
    val_transforms = get_transforms(stage="valid", image_size=image_size)
    train_ds = CloudDataset(train_df, img_dir, image_size=image_size, transforms=None)
    val_ds = CloudDataset(val_df, img_dir, image_size=image_size, transforms=val_transforms)

    # Progressive augmentation
    prog_aug = ProgressiveAugmentation(
        image_size=image_size,
        warmup_until=cfg["augmentation"]["warmup_until"],
        moderate_until=cfg["augmentation"]["moderate_until"],
    )

    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    # Model
    epochs = args.epochs or cfg["training"]["epochs"]
    module = CloudSegModule(
        model_type=cfg["model"]["type"],
        encoder_name=cfg["model"].get("encoder_name", "tu-convnext_small"),
        segformer_name=cfg["model"].get("segformer_name", ""),
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
        image_size=image_size,
        lr=cfg["training"]["lr"],
        decoder_lr_factor=cfg["training"]["decoder_lr_factor"],
        weight_decay=cfg["training"]["weight_decay"],
        class_weights=cfg["training"].get("class_weights"),
        seg_weight=cfg["training"]["seg_weight"],
        cls_weight=cfg["training"]["cls_weight"],
    )

    # Callbacks
    model_name = cfg["model"]["type"]
    callbacks = [
        ModelCheckpoint(
            dirpath=f"checkpoints/{model_name}_fold{args.fold}",
            filename="{epoch}-{val_mean_dice:.4f}",
            monitor="val_mean_dice",
            mode="max",
            save_top_k=3,
        ),
        EarlyStopping(
            monitor="val_mean_dice",
            mode="max",
            patience=cfg["training"]["patience"],
        ),
        LearningRateMonitor(logging_interval="epoch"),
        AugmentationCallback(train_ds, prog_aug),
        StochasticWeightAveraging(swa_lrs=cfg["training"]["lr"] * 0.1, swa_epoch_start=0.8),
    ]

    # Trainer
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        precision=cfg["training"]["precision"],
        accumulate_grad_batches=cfg["training"]["accumulate_grad_batches"],
        callbacks=callbacks,
        fast_dev_run=args.fast_dev_run,
        log_every_n_steps=10,
    )

    trainer.fit(module, train_loader, val_loader)


if __name__ == "__main__":
    main()
