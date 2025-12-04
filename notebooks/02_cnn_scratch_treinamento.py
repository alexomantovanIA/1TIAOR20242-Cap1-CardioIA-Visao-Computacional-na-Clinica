# %%
"""Treino do modelo CNN baseline (do zero)."""
import matplotlib.pyplot as plt

from cardioia_vision.config import get_default_configs
from cardioia_vision.data.dataset_loader import create_datasets
from cardioia_vision.models.cnn_scratch import create_cnn_scratch_model
from cardioia_vision.training.train import compile_model, save_history, train_model

# %%
configs = get_default_configs()
dataset_config = configs.dataset
training_config = configs.training

# Ajustes específicos para o baseline
training_config.batch_size = 32
training_config.num_epochs = 15

print(training_config)

# %%
train_ds, val_ds, test_ds = create_datasets(dataset_config, training_config)

# %%
model = create_cnn_scratch_model(dataset_config, use_augmentation=True)
compile_model(model, learning_rate=training_config.learning_rate)
model.summary()

# %%
history = train_model(
    model,
    train_ds,
    val_ds,
    training_config=training_config,
    model_name="cnn_scratch",
)

# %%
# Salvar histórico para consulta posterior
save_history(history, training_config.model_dir / "cnn_scratch_history.csv")

# %%
# Plotar curvas de loss e acurácia
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="treino")
plt.plot(history.history["val_loss"], label="val")
plt.title("Loss")
plt.xlabel("Época")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="treino")
plt.plot(history.history["val_accuracy"], label="val")
plt.title("Acurácia")
plt.xlabel("Época")
plt.legend()
plt.tight_layout()
plt.show()

# %%
# Avaliação simples no conjunto de teste
results = model.evaluate(test_ds, verbose=1)
print(dict(zip(model.metrics_names, results)))
