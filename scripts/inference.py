"""Generate submission CSV from trained model checkpoints."""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import CloudDataset, rle_encode, CLASSES
from src.augmentations import get_transforms
from src.models.ensemble import load_model, ensemble_predict
from src.postprocessing import apply_classification_gate, apply_min_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Paths to model checkpoints")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--thresholds", type=str, default=None, help="YAML file with optimized thresholds")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--output", type=str, default="submission.csv")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = tuple(cfg["data"]["image_size"])

    # Load models
    models = []
    for ckpt in args.checkpoints:
        model = load_model(ckpt, model_type=cfg["model"]["type"])
        models.append(model)
    print(f"Loaded {len(models)} models")

    # Load thresholds
    if args.thresholds:
        with open(args.thresholds) as f:
            thresholds = yaml.safe_load(f)
    else:
        thresholds = {
            cls: {"seg_threshold": 0.5, "cls_threshold": 0.5, "min_size": 10000}
            for cls in CLASSES
        }

    # Test dataset
    data_dir = cfg["data"]["data_dir"]
    test_dir = f"{data_dir}/test_images"

    # Create a dummy df for test images
    test_images = sorted(Path(test_dir).glob("*.jpg"))
    rows = []
    for img_path in test_images:
        for cls in CLASSES:
            rows.append({"Image_Label": f"{img_path.name}_{cls}", "EncodedPixels": ""})
    test_df = pd.DataFrame(rows)

    transforms = get_transforms(stage="valid", image_size=image_size)
    test_ds = CloudDataset(test_df, test_dir, image_size=image_size, transforms=transforms)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    # Inference
    results = []
    for batch in tqdm(test_loader, desc="Inference"):
        image = batch["image"]
        img_id = batch["image_id"][0]

        seg_probs, cls_probs = ensemble_predict(models, image, tta=args.tta, device=device)

        # Post-process per class
        for c, cls_name in enumerate(CLASSES):
            t = thresholds[cls_name]
            mask = seg_probs[c].cpu()

            if cls_probs[c].item() < t["cls_threshold"]:
                rle = ""
            else:
                binary_mask = (mask > t["seg_threshold"]).float()
                binary_mask = apply_min_size(binary_mask, t["min_size"])
                # Resize back to original resolution for RLE encoding
                if binary_mask.sum() > 0:
                    binary_mask = F.interpolate(
                        binary_mask.unsqueeze(0).unsqueeze(0),
                        size=(1400, 2100),
                        mode="nearest",
                    ).squeeze()
                    rle = rle_encode(binary_mask.numpy().astype("uint8"))
                else:
                    rle = ""

            results.append({"Image_Label": f"{img_id}_{cls_name}", "EncodedPixels": rle})

    # Save submission
    sub_df = pd.DataFrame(results)
    sub_df.to_csv(args.output, index=False)
    print(f"Submission saved to {args.output} ({len(sub_df)} rows)")


if __name__ == "__main__":
    main()
