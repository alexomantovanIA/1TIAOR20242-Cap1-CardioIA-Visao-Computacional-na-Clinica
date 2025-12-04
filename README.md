# CardioIA – Fase 4: Visão Computacional

Protótipo acadêmico de assistente cardiológico virtual para análise de radiografias de tórax com foco em detecção de pneumonia, incluindo modelos CNN do zero, Transfer Learning (VGG16), Grad-CAM e API Flask simples.

## Estrutura
- `data/raw/chest_xray/` : dataset esperado (train/val/test com NORMAL e PNEUMONIA).
- `src/cardioia_vision/` : módulos de config, dados, modelos, treino e inferência.
- `notebooks/` : scripts-notebooks de pré-processamento, treino e avaliação.
- `api/app_flask.py` : API HTTP para predição.
- `docs/` : templates de relatórios.
- `models/` : onde os pesos treinados são salvos.

## Requisitos
- Python 3.10+
- Instalação: `pip install -r requirements.txt`

## Como rodar (sugestão)
1. Verifique o dataset em `data/raw/chest_xray/` com a estrutura padrão.
2. Execute pré-processamento/exploração: `python notebooks/01_preprocessamento_dataset.py`
3. Treine o baseline CNN: `python notebooks/02_cnn_scratch_treinamento.py`
4. Treine o modelo VGG16 (fases congelada + fine-tuning): `python notebooks/03_transfer_learning_vgg16_resnet.py`
5. Avalie e gere Grad-CAM: `python notebooks/04_avaliacao_explicabilidade_demo.py`

## API Flask
- Subir: `python api/app_flask.py`
- Health check: `curl http://localhost:5000/health`
- Predição (exemplo):
  ```bash
  curl -X POST -F "file=@caminho/para/imagem.jpg" http://localhost:5000/predict
  ```

## Aviso
Projeto acadêmico/educacional. Não usar para diagnóstico real ou tomada de decisão clínica.
