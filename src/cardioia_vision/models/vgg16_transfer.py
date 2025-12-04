"""Modelo de Transfer Learning baseado em VGG16 pré-treinada no ImageNet."""
from __future__ import annotations

import tensorflow as tf

from cardioia_vision.config import DatasetConfig
from cardioia_vision.data.transforms import get_augmentation_layers



def create_vgg16_transfer_model(
    dataset_config: DatasetConfig,
    trainable_base: bool = False,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Cria modelo com base VGG16 e topo customizado para classificação binária."""

    base_model = tf.keras.applications.VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=(dataset_config.image_height, dataset_config.image_width, dataset_config.num_channels),
    )
    base_model.trainable = trainable_base

    inputs = tf.keras.Input(
        shape=(dataset_config.image_height, dataset_config.image_width, dataset_config.num_channels)
    )

    x = tf.keras.layers.Resizing(
        dataset_config.image_height, dataset_config.image_width
    )(inputs)
    if use_augmentation:
        x = get_augmentation_layers()(x)
    x = tf.keras.layers.Lambda(tf.keras.applications.vgg16.preprocess_input, name="vgg16_preprocess")(x)

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="prediction")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="vgg16_transfer")
    return model


def set_trainable_from_layer(model: tf.keras.Model, layer_name: str) -> None:
    """Descongela camadas da base VGG16 a partir de um layer específico."""

    base_model = model.get_layer("vgg16") if "vgg16" in [l.name for l in model.layers] else None
    if base_model is None:
        # Quando VGG16 está como modelo direto (modelo funcional), percorremos as camadas internas.
        target_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
        if target_layers:
            base_model = target_layers[0]
    if base_model is None:
        raise ValueError("Modelo base VGG16 não encontrado para aplicar fine-tuning.")

    trainable_flag = False
    for layer in base_model.layers:
        if layer.name == layer_name:
            trainable_flag = True
        layer.trainable = trainable_flag


__all__ = ["create_vgg16_transfer_model", "set_trainable_from_layer"]
