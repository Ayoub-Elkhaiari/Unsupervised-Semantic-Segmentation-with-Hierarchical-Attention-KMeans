"""Graph-based refinement of cluster assignments."""

from __future__ import annotations

import numpy as np


def refine_assignments_graph_smoothing(
    cluster_probs: np.ndarray,
    height: int,
    width: int,
    alpha: float = 0.8,
    iterations: int = 10,
) -> np.ndarray:
    """Refine assignments with iterative neighborhood averaging on image grid graph.

    Args:
        cluster_probs: (N, K) probabilities for N=H*W nodes.
        height: Spatial height.
        width: Spatial width.
        alpha: Smoothing interpolation factor.
        iterations: Number of smoothing rounds.
    """

    probs = cluster_probs.reshape(height, width, -1).copy()
    original = probs.copy()

    for _ in range(iterations):
        neighbor_avg = np.zeros_like(probs)
        count = np.zeros((height, width, 1), dtype=np.float32)

        neighbor_avg[1:] += probs[:-1]
        count[1:] += 1
        neighbor_avg[:-1] += probs[1:]
        count[:-1] += 1
        neighbor_avg[:, 1:] += probs[:, :-1]
        count[:, 1:] += 1
        neighbor_avg[:, :-1] += probs[:, 1:]
        count[:, :-1] += 1

        neighbor_avg /= np.maximum(count, 1.0)
        probs = alpha * neighbor_avg + (1.0 - alpha) * original
        probs = probs / np.clip(probs.sum(axis=-1, keepdims=True), 1e-8, None)

    return probs.reshape(height * width, -1)
