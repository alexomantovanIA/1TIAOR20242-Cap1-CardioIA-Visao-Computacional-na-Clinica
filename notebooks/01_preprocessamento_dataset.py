# %%
"""Exploração e pré-processamento do dataset de radiografias de tórax."""
from collections import Counter
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import tensorflow as tf

from cardioia_vision.config import get_default_configs
from cardioia_vision.data.dataset_loader import create_datasets

# %%
configs = get_default_configs()
dataset_config = configs.dataset
training_config = configs.training

print("Base do dataset:", dataset_config.base_dir)
print("Classes:", dataset_config.class_names)

# %%
def contar_imagens_por_split(split_dir: Path) -> Dict[str, int]:
    """Conta imagens por classe em um diretório de split."""

    contagem: Dict[str, int] = {}
    for cls in dataset_config.class_names:
        cls_dir = split_dir / cls
        contagem[cls] = len([p for p in cls_dir.iterdir() if p.is_file()])
    return contagem


for nome, caminho in [
    ("treino", dataset_config.train_dir),
    ("validação", dataset_config.val_dir),
    ("teste", dataset_config.test_dir),
]:
    print(f"Contagem no split de {nome}:", contar_imagens_por_split(caminho))

# %%
train_ds, val_ds, test_ds = create_datasets(dataset_config, training_config)

print(train_ds)
print(val_ds)
print(test_ds)

# %%
# Visualizar algumas imagens do primeiro batch de treino
class_names = list(dataset_config.class_names)
image_batch, labels_batch = next(iter(train_ds))
plt.figure(figsize=(10, 10))
for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(image_batch[i].numpy().astype("uint8"))
    label_idx = int(labels_batch[i].numpy())
    plt.title(class_names[label_idx])
    plt.axis("off")
plt.tight_layout()
plt.show()

# %%
print("Shape do batch de imagens:", image_batch.shape)
print("Shape do batch de labels:", labels_batch.shape)

# %%
# Exemplo de iteração segura para checar balanceamento aproximado do batch
batch_counter = Counter()
for _, labels in train_ds.take(5):
    for label in labels.numpy().astype(int):
        batch_counter[int(label)] += 1
print("Distribuição aproximada nas primeiras batches:")
for idx, nome in enumerate(class_names):
    print(f"{nome}: {batch_counter[idx]}")
