"""Progressive augmentation pipeline for cloud segmentation."""

import albumentations as A


def get_transforms(
    stage: str = "warmup",
    image_size: tuple[int, int] = (384, 576),
) -> A.Compose:
    """Get augmentation transforms for a given training stage."""
    h, w = image_size

    if stage == "valid":
        return A.Compose([A.Resize(h, w)])

    if stage == "warmup":
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
        ])

    if stage == "moderate":
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5,
            ),
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3,
            ),
        ])

    if stage == "heavy":
        return A.Compose([
            A.Resize(h, w),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1, scale_limit=0.15, rotate_limit=15, p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.5,
            ),
            A.HueSaturationValue(
                hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3,
            ),
            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(16, 32),
                hole_width_range=(16, 32),
                p=0.3,
            ),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, p=0.2),
        ])

    raise ValueError(f"Unknown stage: {stage}")


class ProgressiveAugmentation:
    """Schedules augmentation stages based on current epoch."""

    def __init__(
        self,
        image_size: tuple[int, int] = (384, 576),
        warmup_until: int = 10,
        moderate_until: int = 25,
    ):
        self.image_size = image_size
        self.warmup_until = warmup_until
        self.moderate_until = moderate_until

    def get_stage(self, epoch: int) -> str:
        if epoch <= self.warmup_until:
            return "warmup"
        elif epoch <= self.moderate_until:
            return "moderate"
        else:
            return "heavy"

    def get_transforms(self, epoch: int) -> A.Compose:
        stage = self.get_stage(epoch)
        return get_transforms(stage=stage, image_size=self.image_size)
