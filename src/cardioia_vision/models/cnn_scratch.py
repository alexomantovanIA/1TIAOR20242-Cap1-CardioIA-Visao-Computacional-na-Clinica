"""Modelo CNN simples treinado do zero para classificação binária."""
from __future__ import annotations

import tensorflow as tf

from cardioia_vision.config import DatasetConfig
from cardioia_vision.data.transforms import (
    get_augmentation_layers,
    get_preprocessing_layers,
)


def create_cnn_scratch_model(
    dataset_config: DatasetConfig, use_augmentation: bool = True
) -> tf.keras.Model:
    """Cria uma CNN baseline com três blocos convolucionais.

    A arquitetura aplica pré-processamento (resize + normalização), opcionalmente
    data augmentation, seguido de três blocos Conv2D + Conv2D + MaxPool, camada
    densa de 256 unidades com Dropout e saída sigmoid para classificação binária.
    """

    inputs = tf.keras.Input(
        shape=(dataset_config.image_height, dataset_config.image_width, dataset_config.num_channels)
    )

    x = get_preprocessing_layers(dataset_config)(inputs)
    if use_augmentation:
        x = get_augmentation_layers()(x)

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, (3, 3), activation="relu", padding="same")(x)
        x = tf.keras.layers.Conv2D(filters, (3, 3), activation="relu", padding="same")(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="cnn_scratch")
    return model


__all__ = ["create_cnn_scratch_model"]
