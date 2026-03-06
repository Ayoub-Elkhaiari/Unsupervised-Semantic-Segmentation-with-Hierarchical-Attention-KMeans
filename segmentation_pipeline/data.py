"""Data loading and augmentation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import tensorflow as tf


def _read_image(path: tf.Tensor, image_size: int) -> tf.Tensor:
    image = tf.io.read_file(path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, (image_size, image_size))
    image = tf.cast(image, tf.float32) / 255.0
    return image


def _read_mask(path: tf.Tensor, image_size: int) -> tf.Tensor:
    mask = tf.io.read_file(path)
    mask = tf.image.decode_image(mask, channels=1, expand_animations=False)
    mask = tf.image.resize(mask, (image_size, image_size), method="nearest")
    mask = tf.cast(mask[..., 0], tf.int32)
    return mask


def random_augmentation(image: tf.Tensor) -> tf.Tensor:
    """Apply light color/geometry augmentations for contrastive training."""

    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.12)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image


def build_unsupervised_dataset(
    image_paths: Iterable[Path],
    image_size: int,
    batch_size: int,
    training: bool = True,
) -> tf.data.Dataset:
    """Create a dataset that returns two augmented views and the source image."""

    paths = [str(p) for p in image_paths]
    ds = tf.data.Dataset.from_tensor_slices(paths)
    if training:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)

    def mapper(path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        image = _read_image(path, image_size)
        view1 = random_augmentation(image)
        view2 = random_augmentation(image)
        return view1, view2, image

    ds = ds.map(mapper, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_eval_dataset(
    image_paths: Iterable[Path],
    mask_paths: Optional[Iterable[Path]],
    image_size: int,
    batch_size: int,
) -> tf.data.Dataset:
    """Build evaluation dataset. Masks are optional for unlabeled custom sets."""

    image_list = [str(p) for p in image_paths]
    image_ds = tf.data.Dataset.from_tensor_slices(image_list)

    if mask_paths is None:

        def mapper_only(path: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            image = _read_image(path, image_size)
            return image, tf.zeros((image_size, image_size), dtype=tf.int32)

        ds = image_ds.map(mapper_only, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        mask_list = [str(p) for p in mask_paths]
        mask_ds = tf.data.Dataset.from_tensor_slices(mask_list)
        ds = tf.data.Dataset.zip((image_ds, mask_ds))

        def mapper(path_im: tf.Tensor, path_mask: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            image = _read_image(path_im, image_size)
            mask = _read_mask(path_mask, image_size)
            return image, mask

        ds = ds.map(mapper, num_parallel_calls=tf.data.AUTOTUNE)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def discover_image_mask_paths(root: Path) -> tuple[list[Path], Optional[list[Path]]]:
    """Discover custom dataset structure under root/images and root/masks."""

    image_paths = sorted((root / "images").glob("*"))
    mask_dir = root / "masks"
    if not mask_dir.exists():
        return image_paths, None

    mask_paths = sorted(mask_dir.glob("*"))
    if len(mask_paths) != len(image_paths):
        raise ValueError("Number of masks must match number of images when masks are provided.")

    return image_paths, mask_paths


def load_bsds500_from_tfds() -> tuple[np.ndarray, np.ndarray]:
    """Optional helper to fetch BSDS500 from tfds when available."""

    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError("Install tensorflow-datasets to use BSDS500 loading") from exc

    ds = tfds.load("bsds500", split="train", as_supervised=True)
    images, labels = [], []
    for image, label in tfds.as_numpy(ds):
        images.append(image)
        labels.append(label)
    return np.asarray(images), np.asarray(labels)
