"""Configuration dataclasses for training and evaluation."""

from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    """Container for hyperparameters used across scripts."""

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    image_size: int = 128
    batch_size: int = 4

    # ------------------------------------------------------------------ #
    # Model architecture
    # ------------------------------------------------------------------ #
    latent_dim: int = 128
    num_heads: int = 4
    transformer_dim: int = 256
    mlp_dim: int = 512
    num_transformer_blocks: int = 4

    # ------------------------------------------------------------------ #
    # Optimiser
    # ------------------------------------------------------------------ #
    learning_rate: float = 1e-4
    epochs: int = 20

    # ------------------------------------------------------------------ #
    # Clustering
    # ------------------------------------------------------------------ #
    num_clusters: int = 8

    # Number of epochs to train with rec + con only before clustering
    # starts.  Gives the encoder time to form meaningful features before
    # KMeans sees them.  Rule of thumb: ~15-20% of total epochs.
    warmup_epochs: int = 5

    # How often (in epochs, after warmup) to re-fit KMeans and refresh
    # pseudo-labels.  Too frequent -> unstable labels.
    # Too infrequent -> stale labels.  Every 5 epochs is a safe default.
    kmeans_update_interval: int = 5

    # ------------------------------------------------------------------ #
    # Loss weights
    # ------------------------------------------------------------------ #
    temperature: float = 0.2
    contrastive_weight: float = 1.0
    reconstruction_weight: float = 1.0
    cluster_weight: float = 1.0
    smoothness_weight: float = 0.2

    # Weight for entropy regularisation loss.  Penalises the model when
    # all pixels collapse to a single cluster.  0.5 is a safe starting
    # point; increase to 1.0 if collapse persists.
    entropy_weight: float = 0.5

    # ------------------------------------------------------------------ #
    # Graph refinement (evaluation)
    # ------------------------------------------------------------------ #
    graph_refine_iters: int = 10
    graph_alpha: float = 0.8

    # ------------------------------------------------------------------ #
    # Reproducibility
    # ------------------------------------------------------------------ #
    seed: int = 42