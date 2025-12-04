"""Implementação de Grad-CAM para explicabilidade."""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import tensorflow as tf


def generate_grad_cam(
    model: tf.keras.Model, img_array: np.ndarray, last_conv_layer_name: str
) -> np.ndarray:
    """Gera heatmap Grad-CAM para a classe positiva (label 1).

    Parâmetros
    ----------
    model : tf.keras.Model
        Modelo já treinado.
    img_array : np.ndarray
        Array da imagem pré-processada com shape (1, H, W, C).
    last_conv_layer_name : str
        Nome da última camada convolucional para extrair os gradientes.
    """

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_heatmap_on_image(
    original_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4
) -> np.ndarray:
    """Aplica o heatmap sobre a imagem original e retorna imagem RGB."""

    if original_img.dtype != np.uint8:
        base_img = np.clip(original_img * 255.0, 0, 255).astype(np.uint8)
    else:
        base_img = original_img

    heatmap_resized = cv2.resize(heatmap, (base_img.shape[1], base_img.shape[0]))
    heatmap_rescaled = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_rescaled, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(base_img, 1 - alpha, heatmap_color, alpha, 0)
    return overlay


__all__ = ["generate_grad_cam", "overlay_heatmap_on_image"]
