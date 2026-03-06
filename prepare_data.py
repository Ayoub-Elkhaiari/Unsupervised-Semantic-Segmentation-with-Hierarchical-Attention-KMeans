"""
Prepare BSDS500 dataset for segmentation_pipeline.

Converts:
data/images/{train,val,test}/*.jpg
data/ground_truth/{train,val,test}/*.mat

Into:
data/bsds_prepared/{train,val,test}/
    images/
    masks/
"""

from pathlib import Path
import scipy.io as sio
import numpy as np
from PIL import Image
import shutil

# Project root
ROOT = Path(__file__).parent

DATA_ROOT = ROOT / "data"
IMAGES_ROOT = DATA_ROOT / "images"
GT_ROOT = DATA_ROOT / "ground_truth"

OUTPUT_ROOT = DATA_ROOT / "bsds_prepared"

SPLITS = ["train", "val", "test"]


def extract_first_segmentation(mat_path: Path) -> np.ndarray:
    """
    Extract first human annotation from BSDS .mat file.
    """
    mat = sio.loadmat(mat_path)
    # BSDS structure: groundTruth[0][i][0][0][0]
    seg = mat["groundTruth"][0][0][0][0][0]
    return seg.astype(np.uint8)


def prepare_split(split: str):
    print(f"\nProcessing split: {split}")

    image_dir = IMAGES_ROOT / split
    gt_dir = GT_ROOT / split

    out_image_dir = OUTPUT_ROOT / split / "images"
    out_mask_dir = OUTPUT_ROOT / split / "masks"

    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(image_dir.glob("*.jpg"))

    for img_path in image_paths:
        name = img_path.stem
        gt_path = gt_dir / f"{name}.mat"

        if not gt_path.exists():
            print(f"Warning: No GT found for {name}")
            continue

        # Copy image
        shutil.copy(img_path, out_image_dir / f"{name}.jpg")

        # Convert mask
        seg = extract_first_segmentation(gt_path)
        Image.fromarray(seg).save(out_mask_dir / f"{name}.png")

    print(f"Finished split: {split}")


def main():
    for split in SPLITS:
        prepare_split(split)

    print("\nDataset preparation complete.")
    print(f"Prepared dataset available at: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()