"""API Flask simples para predição de pneumonia em radiografias (protótipo)."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, request

from cardioia_vision.config import get_default_configs
from cardioia_vision.inference.predict import load_model, prepare_image, predict_image

app = Flask(__name__)

configs = get_default_configs()
dataset_config = configs.dataset
training_config = configs.training

MODEL_PATH = training_config.model_dir / "vgg16_transfer.keras"
loaded_model = None  # cache global


@app.get("/health")
def health() -> tuple[dict, int]:
    """Endpoint de saúde simples."""

    return {"status": "ok", "service": "cardioia-vision"}, 200


def get_model() -> Optional[object]:
    """Carrega o modelo apenas uma vez e reutiliza."""

    global loaded_model
    if loaded_model is None:
        if not MODEL_PATH.exists():
            return None
        loaded_model = load_model(MODEL_PATH)
    return loaded_model


@app.post("/predict")
def predict() -> tuple[dict, int]:
    """Recebe uma imagem via multipart/form-data (campo 'file') e retorna predição."""

    if "file" not in request.files:
        return {"erro": "Envie um arquivo no campo 'file'."}, 400

    model = get_model()
    if model is None:
        return {"erro": "Modelo não encontrado. Treine e salve antes de usar a API."}, 500

    file_storage = request.files["file"]
    if file_storage.filename == "":
        return {"erro": "Nome de arquivo vazio."}, 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file_storage.filename).suffix) as tmp:
        file_path = Path(tmp.name)
        file_storage.save(tmp.name)

    try:
        img_array = prepare_image(
            file_path, dataset_config, for_vgg16=True, return_base_image=False
        )
        resultado = predict_image(model, img_array, dataset_config, threshold=0.5)
        mensagem = (
            "Protótipo educacional. Não use para diagnóstico médico."
        )
        resposta = {
            "classe": resultado["classe"],
            "probabilidade": resultado["probabilidade"],
            "mensagem": mensagem,
        }
        return jsonify(resposta), 200
    finally:
        file_path.unlink(missing_ok=True)


@app.get("/")
def home() -> str:
    """Página simples com formulário de upload."""

    return """
    <html>
        <head><title>CardioIA Visão</title></head>
        <body>
            <h2>Upload de radiografia (protótipo)</h2>
            <form method="post" action="/predict" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*" required>
                <button type="submit">Enviar</button>
            </form>
            <p><strong>Aviso:</strong> protótipo educacional, não é diagnóstico médico.</p>
        </body>
    </html>
    """


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
