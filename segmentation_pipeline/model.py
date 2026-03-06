"""Hierarchical attention autoencoder and clustering modules."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


class TransformerBlock(layers.Layer):
    """Standard transformer block with residual self-attention and MLP."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.dropout1 = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.mlp = tf.keras.Sequential(
            [
                layers.Dense(mlp_dim, activation="gelu"),
                layers.Dropout(dropout),
                layers.Dense(embed_dim),
                layers.Dropout(dropout),
            ]
        )

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        attn_out = self.attn(self.norm1(x), self.norm1(x), training=training)
        x = x + self.dropout1(attn_out, training=training)
        x = x + self.mlp(self.norm2(x), training=training)
        return x


class HierarchicalAttentionEncoder(tf.keras.Model):
    """Multi-scale encoder: early local conv features + later global attention."""

    def __init__(self, latent_dim: int, num_heads: int, mlp_dim: int, num_blocks: int):
        super().__init__()
        self.local_stem = tf.keras.Sequential(
            [
                layers.Conv2D(64, 3, strides=1, padding="same", activation="relu"),
                layers.Conv2D(64, 3, strides=1, padding="same", activation="relu"),
                layers.MaxPool2D(2),
                layers.Conv2D(128, 3, strides=1, padding="same", activation="relu"),
                layers.MaxPool2D(2),
            ]
        )
        self.proj = layers.Dense(latent_dim)
        self.blocks = [TransformerBlock(latent_dim, num_heads, mlp_dim) for _ in range(num_blocks)]
        self.norm = layers.LayerNormalization(epsilon=1e-6)

    def call(self, images: tf.Tensor, training: bool = False) -> tuple[tf.Tensor, tuple[int, int]]:
        fmap = self.local_stem(images, training=training)
        b, h, w, c = tf.unstack(tf.shape(fmap))
        tokens = tf.reshape(fmap, [b, h * w, c])
        tokens = self.proj(tokens)
        for block in self.blocks:
            tokens = block(tokens, training=training)
        tokens = self.norm(tokens)
        return tokens, (h, w)


class SegmentationAutoencoder(tf.keras.Model):
    """Encoder + decoder + projection heads for clustering and contrastive learning."""

    def __init__(self, latent_dim: int, num_heads: int, mlp_dim: int, num_blocks: int, num_clusters: int):
        super().__init__()
        self.encoder = HierarchicalAttentionEncoder(latent_dim, num_heads, mlp_dim, num_blocks)
        self.cluster_head = layers.Dense(num_clusters)
        self.projector = tf.keras.Sequential(
            [
                layers.Dense(latent_dim, activation="relu"),
                layers.Dense(latent_dim),
            ]
        )
        self.decoder = tf.keras.Sequential(
            [
                layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu"),
                layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu"),
                layers.Conv2D(3, 3, padding="same", activation="sigmoid"),
            ]
        )

    def call(self, images: tf.Tensor, training: bool = False) -> dict[str, tf.Tensor]:
        tokens, (h, w) = self.encoder(images, training=training)
        cluster_logits = self.cluster_head(tokens)
        projected = self.projector(tokens)

        b = tf.shape(images)[0]
        fmap = tf.reshape(tokens, [b, h, w, -1])
        recon = self.decoder(fmap, training=training)

        return {
            "tokens": tokens,
            "cluster_logits": cluster_logits,
            "projected": projected,
            "reconstruction": recon,
            "feature_hw": tf.convert_to_tensor([h, w]),
        }
