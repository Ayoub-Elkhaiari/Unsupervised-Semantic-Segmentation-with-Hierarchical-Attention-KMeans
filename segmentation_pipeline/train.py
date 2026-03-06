"""Training entrypoints for hierarchical attention + contrastive clustering."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import tensorflow as tf
from sklearn.cluster import MiniBatchKMeans

from .config import ExperimentConfig
from .data import build_unsupervised_dataset, discover_image_mask_paths
from .losses import (
    cluster_entropy_reg,
    deepcluster_loss,
    reconstruction_loss,
    simclr_nt_xent,
    spatial_smoothness_loss,
)
from .model import SegmentationAutoencoder


# ---------------------------------------------------------------------------
# KMeans helpers
# ---------------------------------------------------------------------------

def _fit_kmeans(
    model: SegmentationAutoencoder,
    image_paths: list[Path],
    cfg: ExperimentConfig,
) -> MiniBatchKMeans:
    """Extract token features from the current model and fit KMeans."""

    ds = build_unsupervised_dataset(
        image_paths, cfg.image_size, cfg.batch_size, training=False
    )
    embeddings: list[np.ndarray] = []

    for _, _, images in ds:
        outputs = model(images, training=False)
        token_features = outputs["tokens"].numpy().reshape(-1, cfg.latent_dim)
        embeddings.append(token_features)

    features = np.concatenate(embeddings, axis=0)

    kmeans = MiniBatchKMeans(
        n_clusters=cfg.num_clusters,
        random_state=cfg.seed,
        batch_size=2048,
        n_init=10,          # more initialisations → less likely to collapse
    )
    kmeans.fit(features)

    # Log cluster size distribution so we can spot collapse early
    labels = kmeans.labels_
    unique, counts = np.unique(labels, return_counts=True)
    dist = ", ".join(f"C{u}:{c}" for u, c in zip(unique, counts))
    print(f"  [KMeans] cluster sizes: {dist}")

    return kmeans


def _kmeans_predict_labels(
    kmeans: MiniBatchKMeans, tokens: tf.Tensor
) -> tf.Tensor:
    flat = tf.reshape(tokens, [-1, tf.shape(tokens)[-1]]).numpy()
    labels = kmeans.predict(flat)
    return tf.convert_to_tensor(
        labels.reshape(tokens.shape[0], tokens.shape[1]), dtype=tf.int32
    )


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    root_dir: Path,
    output_dir: Path,
    cfg: Optional[ExperimentConfig] = None,
) -> Path:
    """Train the model on a custom dataset located at root_dir/images.

    Training is split into two phases:
    
    1. **Warmup** (epochs 0 … cfg.warmup_epochs-1):
       Only reconstruction + contrastive losses are active.
       This lets the encoder build meaningful features before KMeans runs.

    2. **Full training** (epochs cfg.warmup_epochs … cfg.epochs-1):
       KMeans is re-fitted every ``cfg.kmeans_update_interval`` epochs.
       All four losses (rec, con, clu, smooth) plus entropy regularisation
       are active.
    """

    cfg = cfg or ExperimentConfig()
    tf.random.set_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    image_paths, _ = discover_image_mask_paths(root_dir)
    if not image_paths:
        raise ValueError(f"No images found in {root_dir / 'images'}")

    train_ds = build_unsupervised_dataset(
        image_paths, cfg.image_size, cfg.batch_size, training=True
    )

    # ------------------------------------------------------------------
    # Model & optimiser
    # ------------------------------------------------------------------
    model = SegmentationAutoencoder(
        latent_dim=cfg.latent_dim,
        num_heads=cfg.num_heads,
        mlp_dim=cfg.mlp_dim,
        num_blocks=cfg.num_transformer_blocks,
        num_clusters=cfg.num_clusters,
    )
    optimizer = tf.keras.optimizers.Adam(cfg.learning_rate)

    # KMeans is intentionally None until after the warmup phase
    kmeans: Optional[MiniBatchKMeans] = None

    # ------------------------------------------------------------------
    # Epoch loop
    # ------------------------------------------------------------------
    for epoch in range(cfg.epochs):

        in_warmup = epoch < cfg.warmup_epochs

        # Fit / refresh KMeans once warmup is done, every N epochs
        if (
            not in_warmup
            and (epoch - cfg.warmup_epochs) % cfg.kmeans_update_interval == 0
        ):
            print(f"  [KMeans] fitting on epoch {epoch + 1} features …")
            kmeans = _fit_kmeans(model, image_paths, cfg)

        # Accumulate per-epoch loss statistics
        epoch_losses: dict[str, list[float]] = {
            k: [] for k in ("total", "rec", "con", "clu", "smooth", "entropy")
        }

        # --------------------------------------------------------------
        # Batch loop
        # --------------------------------------------------------------
        for view1, view2, base in train_ds:

            with tf.GradientTape() as tape:

                out1 = model(view1, training=True)
                out2 = model(view2, training=True)
                outb = model(base, training=True)

                # Always-active losses
                rec = reconstruction_loss(base, outb["reconstruction"])
                con = simclr_nt_xent(
                    out1["projected"], out2["projected"], cfg.temperature
                )

                # Clustering losses — only after warmup
                if not in_warmup and kmeans is not None:
                    pseudo = _kmeans_predict_labels(kmeans, outb["tokens"])
                    clu = deepcluster_loss(outb["cluster_logits"], pseudo)

                    probs = tf.nn.softmax(outb["cluster_logits"], axis=-1)
                    h = outb["feature_hw"][0]
                    w = outb["feature_hw"][1]
                    smooth = spatial_smoothness_loss(probs, h, w)

                    # Entropy regularisation: prevents all pixels collapsing
                    # to a single cluster by encouraging uniform usage.
                    entropy = cluster_entropy_reg(probs)
                else:
                    clu    = tf.constant(0.0)
                    smooth = tf.constant(0.0)
                    entropy = tf.constant(0.0)

                total = (
                    cfg.reconstruction_weight * rec
                    + cfg.contrastive_weight   * con
                    + cfg.cluster_weight       * clu
                    + cfg.smoothness_weight    * smooth
                    + cfg.entropy_weight       * entropy
                )

            grads = tape.gradient(total, model.trainable_variables)

            # Clip gradients to avoid instability
            grads, _ = tf.clip_by_global_norm(grads, 1.0)

            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            epoch_losses["total"].append(float(total))
            epoch_losses["rec"].append(float(rec))
            epoch_losses["con"].append(float(con))
            epoch_losses["clu"].append(float(clu))
            epoch_losses["smooth"].append(float(smooth))
            epoch_losses["entropy"].append(float(entropy))

        # --------------------------------------------------------------
        # Epoch summary (averages, not last-batch values)
        # --------------------------------------------------------------
        avg = {k: np.mean(v) for k, v in epoch_losses.items()}
        phase = "warmup" if in_warmup else "train"
        print(
            f"Epoch {epoch + 1:>3}/{cfg.epochs} [{phase}] "
            f"total={avg['total']:.4f}  "
            f"rec={avg['rec']:.4f}  "
            f"con={avg['con']:.4f}  "
            f"clu={avg['clu']:.4f}  "
            f"smooth={avg['smooth']:.4f}  "
            f"entropy={avg['entropy']:.4f}"
        )

    # ------------------------------------------------------------------
    # Save artefacts
    # ------------------------------------------------------------------
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = output_dir / "model.weights.h5"
    model.save_weights(ckpt_path)

    with open(output_dir / "config.txt", "w", encoding="utf-8") as fp:
        fp.write(str(asdict(cfg)))

    print(f"\nWeights saved to {ckpt_path}")
    return ckpt_path