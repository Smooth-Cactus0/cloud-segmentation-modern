"""Generate stratified k-fold splits for multi-label cloud segmentation."""

import argparse
from pathlib import Path

import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

from src.dataset import CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="understanding_cloud_organization")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="data/folds.csv")
    args = parser.parse_args()

    train_csv = Path(args.data_dir) / "train.csv"
    df = pd.read_csv(train_csv)

    # Pivot: one row per image, columns = class presence (0/1)
    df["image_id"] = df["Image_Label"].apply(lambda x: x.rsplit("_", 1)[0])
    df["class_name"] = df["Image_Label"].apply(lambda x: x.rsplit("_", 1)[1])
    df["has_mask"] = df["EncodedPixels"].notna().astype(int)

    pivot = df.pivot_table(
        index="image_id", columns="class_name", values="has_mask", fill_value=0
    ).reset_index()

    # Multi-label stratified k-fold
    X = pivot["image_id"].values
    y = pivot[CLASSES].values

    mskf = MultilabelStratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    pivot["fold"] = -1
    for fold, (_, val_idx) in enumerate(mskf.split(X, y)):
        pivot.loc[val_idx, "fold"] = fold

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pivot[["image_id", "fold"]].to_csv(output_path, index=False)
    print(f"Saved {len(pivot)} images with {args.n_folds} folds to {output_path}")

    # Print class distribution per fold
    for fold in range(args.n_folds):
        fold_mask = pivot["fold"] == fold
        print(f"\nFold {fold} ({fold_mask.sum()} images):")
        for cls in CLASSES:
            count = pivot.loc[fold_mask, cls].sum()
            print(f"  {cls}: {count} ({count / fold_mask.sum() * 100:.1f}%)")


if __name__ == "__main__":
    main()
