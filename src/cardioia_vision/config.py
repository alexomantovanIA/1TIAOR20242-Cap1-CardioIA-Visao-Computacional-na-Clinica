"""Configurações centrais para datasets e treino do CardioIA Visão Computacional."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class DatasetConfig:
    """Configurações de dataset e dimensões de imagem."""

    base_dir: Path
    train_dir: Path
    val_dir: Path
    test_dir: Path
    image_height: int = 224
    image_width: int = 224
    num_channels: int = 3
    class_names: tuple[str, str] = ("NORMAL", "PNEUMONIA")


@dataclass(slots=True)
class TrainingConfig:
    """Configurações de hiperparâmetros e caminhos de treino."""

    batch_size: int
    num_epochs: int
    learning_rate: float
    fine_tuning_learning_rate: float
    model_dir: Path
    random_seed: int = 42


@dataclass(slots=True)
class DefaultConfigs:
    """Pacote de configurações padrão usadas nos scripts."""

    dataset: DatasetConfig
    training: TrainingConfig


def get_default_configs() -> DefaultConfigs:
    """Cria configs padrão com paths baseados na estrutura do projeto.

    Retorna
    -------
    DefaultConfigs
        Instâncias pré-configuradas para dataset e treino.
    """

    base_dir = Path(__file__).resolve().parents[2]
    data_base = base_dir / "data" / "raw" / "chest_xray"
    model_dir = base_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    dataset_config = DatasetConfig(
        base_dir=data_base,
        train_dir=data_base / "train",
        val_dir=data_base / "val",
        test_dir=data_base / "test",
    )

    training_config = TrainingConfig(
        batch_size=32,
        num_epochs=15,
        learning_rate=1e-4,
        fine_tuning_learning_rate=1e-5,
        model_dir=model_dir,
        random_seed=42,
    )

    return DefaultConfigs(dataset=dataset_config, training=training_config)


__all__ = [
    "DatasetConfig",
    "TrainingConfig",
    "DefaultConfigs",
    "get_default_configs",
]
