"""Visualization helpers for embedding space and segmentation overlays."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


def embed_with_umap_or_tsne(features: np.ndarray, random_state: int = 42) -> np.ndarray:
    """Project high-dimensional features to 2D using UMAP fallback to t-SNE."""

    try:
        import umap

        reducer = umap.UMAP(n_components=2, random_state=random_state)
        return reducer.fit_transform(features)
    except Exception:
        tsne = TSNE(n_components=2, random_state=random_state, init="pca")
        return tsne.fit_transform(features)


def save_cluster_scatter(embedding_2d: np.ndarray, labels: np.ndarray, out_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=labels, s=4, cmap="tab20")
    plt.title("Latent Cluster Embeddings")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def overlay_segmentation(image: np.ndarray, seg_mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend segmentation colors onto an RGB image."""

    palette = plt.cm.get_cmap("tab20", int(seg_mask.max() + 1))
    color_mask = palette(seg_mask)[..., :3]
    overlay = (1.0 - alpha) * image + alpha * color_mask
    return np.clip(overlay, 0.0, 1.0)


def save_overlay(image: np.ndarray, seg_mask: np.ndarray, out_path: Path) -> None:
    vis = overlay_segmentation(image, seg_mask)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.imshow(vis)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
