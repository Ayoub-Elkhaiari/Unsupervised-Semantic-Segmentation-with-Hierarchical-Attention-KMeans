"""Evaluation metrics for unsupervised segmentation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from skimage.segmentation import find_boundaries


def pixel_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    return float(np.mean(pred == target))


def boundary_precision_recall(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    pred_b = find_boundaries(pred_mask, mode="inner")
    gt_b = find_boundaries(gt_mask, mode="inner")

    tp = np.logical_and(pred_b, gt_b).sum()
    fp = np.logical_and(pred_b, np.logical_not(gt_b)).sum()
    fn = np.logical_and(np.logical_not(pred_b), gt_b).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return float(precision), float(recall)


def compute_segmentation_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Compute NMI, ARI, pixel accuracy, and boundary precision/recall."""

    pred_flat = pred.reshape(-1)
    gt_flat = gt.reshape(-1)

    nmi = normalized_mutual_info_score(gt_flat, pred_flat)
    ari = adjusted_rand_score(gt_flat, pred_flat)
    acc = pixel_accuracy(pred, gt)
    b_prec, b_rec = boundary_precision_recall(pred, gt)

    return {
        "nmi": float(nmi),
        "ari": float(ari),
        "pixel_accuracy": float(acc),
        "boundary_precision": b_prec,
        "boundary_recall": b_rec,
    }
