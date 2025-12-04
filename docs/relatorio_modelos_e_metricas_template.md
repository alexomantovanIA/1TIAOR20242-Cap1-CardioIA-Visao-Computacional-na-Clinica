# Relatório de Modelos e Métricas

## Introdução
- Objetivo dos experimentos de modelagem para detecção de pneumonia.
- Contexto acadêmico e caráter não diagnóstico.

## Arquitetura: CNN do Zero
- Descrição do backbone (3 blocos Conv2D + MaxPool).
- Camadas densas finais, dropout e ativação sigmoid.
- Hiperparâmetros principais utilizados.

## Arquitetura: Transfer Learning (VGG16)
- Base VGG16 com topo customizado (GlobalAveragePooling + Dense 256 + Dropout).
- Estratégia de congelamento inicial da base e fase de fine-tuning.
- Learning rates usados em cada fase.

## Configuração de Treino
- Tamanho do batch, número de épocas, callbacks (EarlyStopping/Checkpoint).
- Caminho dos modelos salvos e random seed.

## Resultados
- Acurácia, Precisão, Recall, F1 no conjunto de teste para cada modelo.
- Matrizes de confusão para cada arquitetura.

## Comparação Entre Modelos
- Vantagens e desvantagens observadas do baseline vs VGG16.
- Discussão sobre generalização, overfitting e tempo de treino.

## Discussão Crítica e Próximos Passos
- Limitações do dataset e possíveis vieses.
- Sugestões de melhorias: data augmentation adicional, regularização, ajuste de threshold.
- Ideias futuras: ensembles, outras arquiteturas (ResNet, EfficientNet) e calibração de probabilidades.
