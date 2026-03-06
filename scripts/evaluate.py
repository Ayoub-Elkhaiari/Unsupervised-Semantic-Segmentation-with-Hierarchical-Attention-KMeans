"""CLI for evaluating graph-refined unsupervised segmentation."""

from __future__ import annotations

import argparse
from pathlib import Path

from segmentation_pipeline.config import ExperimentConfig
from segmentation_pipeline.evaluate import evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True, help="Dataset root with images/ and optional masks/")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_clusters", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_clusters=args.num_clusters,
    )
    metrics = evaluate(args.data_root, args.checkpoint, args.output_dir, cfg)
    if metrics:
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
    else:
        print("No ground-truth masks found, only visualizations were generated.")


if __name__ == "__main__":
    main()
