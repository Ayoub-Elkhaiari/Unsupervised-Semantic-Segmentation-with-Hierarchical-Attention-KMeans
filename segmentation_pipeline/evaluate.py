"""Evaluation and visualization for trained unsupervised segmentation model."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf

from .config import ExperimentConfig
from .data import build_eval_dataset, discover_image_mask_paths
from .evaluation import compute_segmentation_metrics
from .graph_refinement import refine_assignments_graph_smoothing
from .model import SegmentationAutoencoder
from .visualization import embed_with_umap_or_tsne, save_cluster_scatter, save_overlay


def evaluate(root_dir: Path, checkpoint: Path, output_dir: Path, cfg: Optional[ExperimentConfig] = None) -> dict[str, float]:
    """Run graph-refined inference, metrics, and visualizations."""

    cfg = cfg or ExperimentConfig()
    image_paths, mask_paths = discover_image_mask_paths(root_dir)
    eval_ds = build_eval_dataset(image_paths, mask_paths, cfg.image_size, cfg.batch_size)

    model = SegmentationAutoencoder(
        latent_dim=cfg.latent_dim,
        num_heads=cfg.num_heads,
        mlp_dim=cfg.mlp_dim,
        num_blocks=cfg.num_transformer_blocks,
        num_clusters=cfg.num_clusters,
    )
    dummy = tf.zeros((1, cfg.image_size, cfg.image_size, 3), dtype=tf.float32)
    model(dummy, training=False)
    model.load_weights(checkpoint)

    metrics_accumulator = []
    embedding_bank, label_bank = [], []
    output_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    for images, gt_masks in eval_ds:
        out = model(images, training=False)
        probs = tf.nn.softmax(out["cluster_logits"], axis=-1).numpy()
        h, w = out["feature_hw"].numpy().tolist()

        for b in range(images.shape[0]):
            refined = refine_assignments_graph_smoothing(
                probs[b],
                height=h,
                width=w,
                alpha=cfg.graph_alpha,
                iterations=cfg.graph_refine_iters,
            )
            seg = refined.argmax(axis=-1).reshape(h, w)
            seg_up = tf.image.resize(seg[..., None], (cfg.image_size, cfg.image_size), method="nearest").numpy()[..., 0]
            seg_up = seg_up.astype(np.int32)

            if mask_paths is not None:
                gt = gt_masks[b].numpy().astype(np.int32)
                metrics_accumulator.append(compute_segmentation_metrics(seg_up, gt))

            im_np = images[b].numpy()
            save_overlay(im_np, seg_up, output_dir / f"overlay_{idx:04d}.png")

            embedding_bank.append(out["tokens"][b].numpy())
            label_bank.append(refined.argmax(axis=-1))
            idx += 1

    features = np.concatenate([e.reshape(-1, e.shape[-1]) for e in embedding_bank], axis=0)
    labels = np.concatenate(label_bank, axis=0)
    emb2d = embed_with_umap_or_tsne(features, random_state=cfg.seed)
    save_cluster_scatter(emb2d, labels, output_dir / "latent_clusters.png")

    if metrics_accumulator:
        keys = metrics_accumulator[0].keys()
        aggregate = {k: float(np.mean([m[k] for m in metrics_accumulator])) for k in keys}
    else:
        aggregate = {}

    return aggregate
