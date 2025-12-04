# %%
"""Treino do modelo com Transfer Learning (VGG16)."""
import matplotlib.pyplot as plt

from cardioia_vision.config import get_default_configs
from cardioia_vision.data.dataset_loader import create_datasets
from cardioia_vision.models.vgg16_transfer import (
    create_vgg16_transfer_model,
    set_trainable_from_layer,
)
from cardioia_vision.training.train import compile_model, save_history, train_model

# %%
configs = get_default_configs()
dataset_config = configs.dataset
training_config = configs.training

training_config.batch_size = 32
training_config.num_epochs = 10  # fase 1 (base congelada)

print(training_config)

# %%
train_ds, val_ds, test_ds = create_datasets(dataset_config, training_config)

# %%
model = create_vgg16_transfer_model(
    dataset_config, trainable_base=False, use_augmentation=True
)
compile_model(model, learning_rate=training_config.learning_rate)
model.summary()

# %%
history_stage1 = train_model(
    model,
    train_ds,
    val_ds,
    training_config=training_config,
    model_name="vgg16_transfer_fase1",
)
save_history(history_stage1, training_config.model_dir / "vgg16_transfer_fase1_history.csv")

# %%
# Fase 2: fine-tuning das últimas camadas
set_trainable_from_layer(model, "block5_conv1")
compile_model(model, learning_rate=training_config.fine_tuning_learning_rate)
training_config.num_epochs = 5

history_stage2 = train_model(
    model,
    train_ds,
    val_ds,
    training_config=training_config,
    model_name="vgg16_transfer",
)
save_history(history_stage2, training_config.model_dir / "vgg16_transfer_fase2_history.csv")

# %%
# Plotar curvas combinadas
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history_stage1.history["loss"], label="fase1_treino")
plt.plot(history_stage1.history["val_loss"], label="fase1_val")
plt.plot(history_stage2.history["loss"], label="fase2_treino")
plt.plot(history_stage2.history["val_loss"], label="fase2_val")
plt.title("Loss")
plt.xlabel("Época")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_stage1.history["accuracy"], label="fase1_treino")
plt.plot(history_stage1.history["val_accuracy"], label="fase1_val")
plt.plot(history_stage2.history["accuracy"], label="fase2_treino")
plt.plot(history_stage2.history["val_accuracy"], label="fase2_val")
plt.title("Acurácia")
plt.xlabel("Época")
plt.legend()
plt.tight_layout()
plt.show()

# %%
# Avaliação no conjunto de teste com o modelo final
results = model.evaluate(test_ds, verbose=1)
print(dict(zip(model.metrics_names, results)))
