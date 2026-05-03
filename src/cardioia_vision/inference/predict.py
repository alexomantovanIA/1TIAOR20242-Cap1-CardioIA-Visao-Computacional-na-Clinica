"""Funções de inferência e utilitários de Grad-CAM."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

from cardioia_vision.config import DatasetConfig
from cardioia_vision.inference.grad_cam import generate_grad_cam, overlay_heatmap_on_image


def load_model(model_path: Path) -> tf.keras.Model:
    """Carrega um modelo Keras salvo."""

    custom_objects = {
        "preprocess_input": tf.keras.applications.vgg16.preprocess_input,
    }
    return tf.keras.models.load_model(model_path, custom_objects=custom_objects)


def prepare_image(
    image_path: Path,
    dataset_config: DatasetConfig,
    for_vgg16: bool = False,
    return_base_image: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Carrega e pré-processa uma imagem para inferência.

    Retorna o array pronto para o modelo e, opcionalmente, a imagem base (uint8)
    já redimensionada para visualizações.
    """

    img = Image.open(image_path).convert("RGB")
    img = img.resize((dataset_config.image_width, dataset_config.image_height))
    img_array = np.array(img).astype("float32")

    base_image = img_array.astype(np.uint8)

    if for_vgg16:
        processed = img_array
    else:
        processed = img_array / 255.0

    processed = np.expand_dims(processed, axis=0)

    if return_base_image:
        return processed, base_image
    return processed


def predict_image(
    model: tf.keras.Model,
    img_array: np.ndarray,
    dataset_config: DatasetConfig,
    threshold: float = 0.5,
) -> Dict[str, float | str]:
    """Realiza predição binária e retorna probabilidade e classe."""

    pred_prob = float(model.predict(img_array, verbose=0)[0][0])
    label_idx = int(pred_prob >= threshold)
    label = dataset_config.class_names[label_idx]

    return {"probabilidade": pred_prob, "classe": label}


def predict_with_grad_cam(
    model: tf.keras.Model,
    image_path: Path,
    dataset_config: DatasetConfig,
    last_conv_layer_name: str,
    threshold: float = 0.5,
    for_vgg16: bool = False,
) -> Tuple[Dict[str, float | str], np.ndarray, np.ndarray]:
    """Realiza predição e retorna também heatmap Grad-CAM e overlay."""

    img_array, base_image = prepare_image(
        image_path, dataset_config, for_vgg16=for_vgg16, return_base_image=True
    )
    prediction = predict_image(model, img_array, dataset_config, threshold)
    heatmap = generate_grad_cam(model, img_array, last_conv_layer_name)
    overlay = overlay_heatmap_on_image(base_image, heatmap)
    return prediction, heatmap, overlay


__all__ = [
    "load_model",
    "prepare_image",
    "predict_image",
    "predict_with_grad_cam",
]
