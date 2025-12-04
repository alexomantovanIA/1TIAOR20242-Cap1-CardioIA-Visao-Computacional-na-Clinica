"""Implementação de Grad-CAM para explicabilidade."""
from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
import tensorflow as tf

_GRAD_MODEL_CACHE: Dict[tuple[int, str], tf.keras.Model] = {}


def _call_layer(layer: tf.keras.layers.Layer, inputs: tf.Tensor) -> tf.Tensor:
    """Executa a camada garantindo que `training=False` quando suportado."""

    try:
        return layer(inputs, training=False)
    except TypeError:
        return layer(inputs)


def _apply_submodel(
    submodel: tf.keras.Model, tensor: tf.Tensor, target_layer_name: str, state: dict
) -> tf.Tensor:
    """Aplica recursivamente camadas internas de um submodelo."""

    for sub_layer in submodel.layers:
        if isinstance(sub_layer, tf.keras.layers.InputLayer):
            continue
        if isinstance(sub_layer, tf.keras.Model):
            tensor = _apply_submodel(sub_layer, tensor, target_layer_name, state)
            continue
        tensor = _call_layer(sub_layer, tensor)
        if sub_layer.name == target_layer_name:
            state["target"] = tensor
    return tensor


def _build_gradcam_model(model: tf.keras.Model, target_layer_name: str) -> tf.keras.Model:
    """Reconstrói grafo até a camada desejada, mesmo dentro de submodelos."""

    inputs = tf.keras.Input(shape=model.input_shape[1:])
    state: Dict[str, tf.Tensor] = {"target": None}

    def _apply_layer(layer: tf.keras.layers.Layer, tensor: tf.Tensor) -> tf.Tensor:
        if isinstance(layer, tf.keras.layers.InputLayer):
            return tensor
        if isinstance(layer, tf.keras.Model):
            return _apply_submodel(layer, tensor, target_layer_name, state)
        new_tensor = _call_layer(layer, tensor)
        if layer.name == target_layer_name:
            state["target"] = new_tensor
        return new_tensor

    output_tensor = inputs
    for top_layer in model.layers:
        if isinstance(top_layer, tf.keras.layers.InputLayer):
            continue
        output_tensor = _apply_layer(top_layer, output_tensor)

    target_tensor = state["target"]
    if target_tensor is None:
        raise ValueError(f"No such layer: {target_layer_name}")

    grad_model = tf.keras.Model(inputs=inputs, outputs=[target_tensor, output_tensor])
    return grad_model


def _get_grad_model(model: tf.keras.Model, target_layer_name: str) -> tf.keras.Model:
    key = (id(model), target_layer_name)
    cached = _GRAD_MODEL_CACHE.get(key)
    if cached is None:
        cached = _build_gradcam_model(model, target_layer_name)
        _GRAD_MODEL_CACHE[key] = cached
    return cached


def _get_layer_recursive(model: tf.keras.Model, layer_name: str) -> tf.keras.layers.Layer:
    """Busca camada por nome incluindo submodelos."""

    try:
        return model.get_layer(layer_name)
    except ValueError:
        for layer in getattr(model, "layers", []):
            if isinstance(layer, tf.keras.Model):
                try:
                    return _get_layer_recursive(layer, layer_name)
                except ValueError:
                    continue
    raise ValueError(f"No such layer: {layer_name}")


def generate_grad_cam(
    model: tf.keras.Model, img_array: np.ndarray, last_conv_layer_name: str
) -> np.ndarray:
    """Gera heatmap Grad-CAM para a classe positiva (label 1)."""

    _ = _get_layer_recursive(model, last_conv_layer_name)
    grad_model = _get_grad_model(model, last_conv_layer_name)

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
