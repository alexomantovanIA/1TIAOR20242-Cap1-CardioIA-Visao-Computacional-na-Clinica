"""Rotinas de compilação e treino de modelos Keras."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import tensorflow as tf

from cardioia_vision.config import TrainingConfig


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    """Compila o modelo com otimizador Adam e binary crossentropy."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )


def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    training_config: TrainingConfig,
    model_name: str,
) -> tf.keras.callbacks.History:
    """Treina o modelo com callbacks de early stopping e checkpoint."""

    training_config.model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = training_config.model_dir / f"{model_name}.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=training_config.num_epochs,
        callbacks=callbacks,
        verbose=1,
    )
    return history


def save_history(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Salva histórico de treino em CSV para reprodutibilidade."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history.history)
    df.to_csv(output_path, index=False)


__all__ = ["compile_model", "train_model", "save_history"]
