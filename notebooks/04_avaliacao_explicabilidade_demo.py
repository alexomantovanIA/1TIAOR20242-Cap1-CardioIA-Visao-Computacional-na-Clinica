# %%
"""Avaliação dos modelos e demonstração de Grad-CAM."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from cardioia_vision.config import get_default_configs
from cardioia_vision.data.dataset_loader import create_datasets
from cardioia_vision.inference.predict import load_model, predict_with_grad_cam
from cardioia_vision.training.metrics import (
    compute_classification_metrics,
    plot_confusion_matrix,
    print_classification_report,
)

# %%
configs = get_default_configs()
dataset_config = configs.dataset
training_config = configs.training
training_config.batch_size = 32

train_ds, val_ds, test_ds = create_datasets(dataset_config, training_config)

# %%
# Carregar modelos salvos
cnn_model_path = training_config.model_dir / "cnn_scratch.keras"
vgg_model_path = training_config.model_dir / "vgg16_transfer.keras"

cnn_model = load_model(cnn_model_path)
vgg_model = load_model(vgg_model_path)

models = {
    "cnn_scratch": {"model": cnn_model, "for_vgg16": False},
    "vgg16_transfer": {"model": vgg_model, "for_vgg16": True},
}

# %%
def avaliar_modelo(model: tf.keras.Model, for_vgg16: bool = False) -> None:
    """Calcula métricas no conjunto de teste e plota matriz de confusão."""

    y_true: list[int] = []
    y_probs: list[float] = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0).ravel()
        y_probs.extend(preds.tolist())
        y_true.extend(labels.numpy().astype(int).tolist())

    y_true_arr = np.array(y_true)
    y_probs_arr = np.array(y_probs)
    y_pred_arr = (y_probs_arr >= 0.5).astype(int)

    metrics = compute_classification_metrics(y_true_arr, y_probs_arr)
    print("Métricas:", metrics)
    print_classification_report(y_true_arr, y_pred_arr, list(dataset_config.class_names))
    plot_confusion_matrix(y_true_arr, y_pred_arr, list(dataset_config.class_names))


for nome, obj in models.items():
    print("\n=== Avaliando:", nome, "===")
    avaliar_modelo(obj["model"], obj["for_vgg16"])

# %%
# Demonstração de Grad-CAM em algumas imagens do conjunto de teste
sample_normal = next(iter(sorted((dataset_config.test_dir / "NORMAL").glob("*"))), None)
sample_pneumonia = next(iter(sorted((dataset_config.test_dir / "PNEUMONIA").glob("*"))), None)

amostras = [
    ("NORMAL", sample_normal),
    ("PNEUMONIA", sample_pneumonia),
]

for rotulo, caminho in amostras:
    if caminho is None:
        continue
    print(f"\nImagem de exemplo ({rotulo}): {caminho}")
    for nome, obj in models.items():
        model = obj["model"]
        for_vgg16 = obj["for_vgg16"]
        last_conv = None
        if nome == "vgg16_transfer":
            last_conv = "block5_conv3"
        else:
            conv_layers = [
                layer.name for layer in model.layers if isinstance(layer, tf.keras.layers.Conv2D)
            ]
            last_conv = conv_layers[-1]

        pred, heatmap, overlay = predict_with_grad_cam(
            model,
            caminho,
            dataset_config,
            last_conv_layer_name=last_conv,
            threshold=0.5,
            for_vgg16=for_vgg16,
        )
        print(f"Modelo {nome} -> classe: {pred['classe']} | prob: {pred['probabilidade']:.3f}")

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        img = plt.imread(caminho)
        plt.imshow(img)
        plt.title(f"Original - {rotulo}")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(overlay)
        plt.title(f"Grad-CAM - {nome}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
