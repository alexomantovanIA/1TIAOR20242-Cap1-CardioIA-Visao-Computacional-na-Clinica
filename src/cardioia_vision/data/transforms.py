"""Camadas de pré-processamento e data augmentation para imagens."""
from __future__ import annotations

import tensorflow as tf

from cardioia_vision.config import DatasetConfig


def get_preprocessing_layers(dataset_config: DatasetConfig) -> tf.keras.Sequential:
    """Retorna pipeline de resize e normalização (0-1) para imagens."""

    return tf.keras.Sequential(
        [
            tf.keras.layers.Resizing(
                dataset_config.image_height, dataset_config.image_width
            ),
            tf.keras.layers.Rescaling(1.0 / 255.0),
        ],
        name="preprocessing",
    )


def get_augmentation_layers() -> tf.keras.Sequential:
    """Retorna transformações leves de data augmentation."""

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.05),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )


__all__ = ["get_preprocessing_layers", "get_augmentation_layers"]
