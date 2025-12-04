"""Métricas de classificação e utilitários de visualização."""
from __future__ import annotations

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred_probs: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Calcula acurácia, precisão, recall e F1 dado um threshold de decisão."""

    y_pred = (y_pred_probs >= threshold).astype(int)
    accuracy = float((y_true == y_pred).mean())
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> None:
    """Plota matriz de confusão com seaborn."""

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predito")
    plt.ylabel("Verdadeiro")
    plt.title("Matriz de Confusão")
    plt.tight_layout()
    plt.show()


def print_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]
) -> None:
    """Imprime relatório de classificação detalhado."""

    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    print(report)


__all__ = [
    "compute_classification_metrics",
    "plot_confusion_matrix",
    "print_classification_report",
]
