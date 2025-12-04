# Relatório de Pré-processamento do Dataset

## Introdução
- Objetivo do experimento e contexto do protótipo CardioIA.
- Breve descrição do problema (detecção de pneumonia em radiografias de tórax).

## Descrição do Dataset
- Fonte: Chest X-Ray Dataset público (train/val/test com NORMAL e PNEUMONIA).
- Quantitativo por classe e por split.
- Observações sobre balanceamento e qualidade das imagens.

## Pipeline de Pré-processamento
- Tamanho final das imagens: 224x224, 3 canais (RGB).
- Normalização: escala 0-1 (CNN do zero) ou `tf.keras.applications.vgg16.preprocess_input` (VGG16).
- Divisão treino/val/test: conforme estrutura original.
- Data augmentation aplicado no treino: flip horizontal, rotação leve, zoom.

## Justificativas das Escolhas
- Racional para o tamanho da imagem e canais.
- Por que aplicar (ou não) data augmentation e qual intensidade.
- Considerações sobre compatibilidade com modelos pré-treinados.

## Limitações e Possíveis Melhorias
- Riscos de overfitting e viés do dataset.
- Estratégias futuras: normalização por paciente, balanceamento, aumento de diversidade.
- Próximos passos sugeridos.
