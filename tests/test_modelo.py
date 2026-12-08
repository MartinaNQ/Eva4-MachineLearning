from pathlib import Path
import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

MODEL_CANDIDATES = [
    Path("modelo_mejorado.keras"),
    Path("modelo_inicial.keras"),
    Path("modelos/modelo_mejorado.keras"),
    Path("modelos/modelo_inicial.keras"),
]


def _get_model_path():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return path
    return None


def test_archivo_modelo_existe():
    model_path = _get_model_path()
    if model_path is None:
        pytest.skip("Archivo de modelo (.keras) no presente en el repositorio.")
    assert model_path.is_file()


def test_carga_y_forma_prediccion():
    model_path = _get_model_path()
    if model_path is None:
        pytest.skip("Archivo de modelo (.keras) no presente en el repositorio.")

    model = tf.keras.models.load_model(model_path)
    assert model.input_shape[1:] == (32, 32, 3)

    sample = np.zeros((1, 32, 32, 3), dtype=np.float32)
    preds = model.predict(sample, verbose=0)

    assert preds.shape == (1, 10)
    assert np.isfinite(preds).all()

    predicted_class = int(np.argmax(preds[0]))
    assert 0 <= predicted_class <= 9
