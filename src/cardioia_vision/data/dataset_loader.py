"""Utilitários para carregamento padronizado de datasets de imagens."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import tensorflow as tf

from cardioia_vision.config import DatasetConfig, TrainingConfig

AUTOTUNE = tf.data.AUTOTUNE


def _load_split(
    directory: Path,
    dataset_config: DatasetConfig,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tf.data.Dataset:
    """Carrega um split específico do dataset usando image_dataset_from_directory."""

    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        class_names=list(dataset_config.class_names),
        color_mode="rgb",
        image_size=(dataset_config.image_height, dataset_config.image_width),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
    )


def create_datasets(
    dataset_config: DatasetConfig, training_config: TrainingConfig
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Cria datasets de treino, validação e teste prontos para treino.

    Cada dataset é batchificado, com shuffle aplicado apenas no split de treino,
    e prefetch para otimizar o pipeline.
    """

    tf.random.set_seed(training_config.random_seed)

    train_ds = _load_split(
        dataset_config.train_dir,
        dataset_config,
        batch_size=training_config.batch_size,
        shuffle=True,
        seed=training_config.random_seed,
    )
    val_ds = _load_split(
        dataset_config.val_dir,
        dataset_config,
        batch_size=training_config.batch_size,
        shuffle=False,
        seed=training_config.random_seed,
    )
    test_ds = _load_split(
        dataset_config.test_dir,
        dataset_config,
        batch_size=training_config.batch_size,
        shuffle=False,
        seed=training_config.random_seed,
    )

    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
    test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, test_ds


__all__ = ["create_datasets"]
