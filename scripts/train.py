"""CLI for training unsupervised segmentation pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from segmentation_pipeline.config import ExperimentConfig
from segmentation_pipeline.train import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True, help="Dataset root with images/ and optional masks/")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/train"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_clusters", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        epochs=args.epochs,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_clusters=args.num_clusters,
    )
    ckpt = train(args.data_root, args.output_dir, cfg)
    print(f"Saved checkpoint to: {ckpt}")


if __name__ == "__main__":
    main()
