import os
import time
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="VisionTech Solutions - Clasificador CIFAR-10",
    layout="wide",
)

CLASES_CIFAR10 = [
    "Avión",
    "Automóvil",
    "Pájaro",
    "Gato",
    "Ciervo",
    "Perro",
    "Rana",
    "Caballo",
    "Barco",
    "Camión",
]

RUTAS_MODELOS = {
    "Modelo Inicial": {
        "ruta": "modelos/modelo_inicial.keras",
        "tipo": "keras",
        "id": "modelo_inicial",
    },
    "Modelo Mejorado": {
        "ruta": "modelos/modelo_mejorado.keras",
        "tipo": "keras",
        "id": "modelo_mejorado",
    },
    "Modelo Optimizado (TFLite)": {
        "ruta": "modelos/modelo_optimizado.tflite",
        "tipo": "tflite",
        "id": "modelo_optimizado",
    },
}


@st.cache_resource
def cargar_modelo_keras(ruta: str):
    return tf.keras.models.load_model(ruta, compile=False)


@st.cache_resource
def cargar_interprete_tflite(ruta: str):
    interpreter = tf.lite.Interpreter(model_path=ruta)
    interpreter.allocate_tensors()
    return interpreter


def preprocesar_imagen(imagen: Image.Image) -> np.ndarray:
    img_rgb = imagen.convert("RGB").resize((32, 32))
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predecir_keras(model, datos: np.ndarray):
    # Warm-up breve para reducir distorsión de primera ejecución
    _ = model(datos, training=False)

    inicio = time.perf_counter()
    salida = model(datos, training=False).numpy()
    latencia_ms = (time.perf_counter() - inicio) * 1000.0

    probs = salida[0].astype(np.float64)
    # Si la salida no suma ~1 (por ejemplo, logits sin softmax), aplicamos softmax
    if not np.isclose(np.sum(probs), 1.0, atol=1e-2):
        exp_vals = np.exp(probs - np.max(probs))
        probs = exp_vals / np.sum(exp_vals)

    idx_clase = int(np.argmax(probs))
    confianza = float(probs[idx_clase])
    return idx_clase, CLASES_CIFAR10[idx_clase], confianza, latencia_ms, probs


def predecir_tflite(interpreter, datos: np.ndarray):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    in_detail = input_details[0]
    out_detail = output_details[0]

    entrada = datos.astype(np.float32)
    in_scale, in_zp = in_detail.get("quantization", (0.0, 0))
    if in_detail["dtype"] != np.float32 and in_scale > 0:
        entrada = np.clip(np.round(entrada / in_scale + in_zp), np.iinfo(in_detail["dtype"]).min, np.iinfo(in_detail["dtype"]).max).astype(in_detail["dtype"])
    else:
        entrada = entrada.astype(in_detail["dtype"])

    interpreter.set_tensor(in_detail["index"], entrada)
    interpreter.invoke()

    inicio = time.perf_counter()
    interpreter.invoke()
    latencia_ms = (time.perf_counter() - inicio) * 1000.0

    salida = interpreter.get_tensor(out_detail["index"])[0].astype(np.float64)
    out_scale, out_zp = out_detail.get("quantization", (0.0, 0))
    if out_detail["dtype"] != np.float32 and out_scale > 0:
        salida = (salida - out_zp) * out_scale

    exp_vals = np.exp(salida - np.max(salida))
    probs = exp_vals / np.sum(exp_vals)

    idx_clase = int(np.argmax(probs))
    confianza = float(probs[idx_clase])
    return idx_clase, CLASES_CIFAR10[idx_clase], confianza, latencia_ms, probs


def ejecutar_inferencia(nombre_opcion: str, datos: np.ndarray):
    info = RUTAS_MODELOS[nombre_opcion]
    ruta = info["ruta"]
    if not os.path.exists(ruta):
        return {
            "disponible": False,
            "error": f"No se encontró el archivo en '{ruta}'.",
            "id_modelo": info["id"],
        }

    try:
        if info["tipo"] == "keras":
            modelo = cargar_modelo_keras(ruta)
            idx, categoria, confianza, latencia_ms, probs = predecir_keras(modelo, datos)
        else:
            interprete = cargar_interprete_tflite(ruta)
            idx, categoria, confianza, latencia_ms, probs = predecir_tflite(interprete, datos)

        return {
            "disponible": True,
            "id_modelo": info["id"],
            "modelo_label": nombre_opcion,
            "idx_clase": idx,
            "categoria": categoria,
            "confianza": confianza,
            "latencia_ms": latencia_ms,
            "probs": probs,
        }
    except Exception as exc:
        return {
            "disponible": False,
            "error": f"Error al ejecutar {info['id']}: {exc}",
            "id_modelo": info["id"],
        }


st.title("Sistema de clasificación de imágenes (CIFAR-10)")
st.caption("VisionTech Solutions - Evaluación Sumativa 4 de Deep Learning")

with st.sidebar:
    st.header("Configuración de inferencia")
    modo_seleccion = st.radio(
        "Modo de ejecución",
        options=[
            "Modelo Inicial",
            "Modelo Mejorado",
            "Modelo Optimizado (TFLite)",
            "Comparar los 3 modelos",
        ],
    )
    st.markdown("---")
    st.subheader("Estado de archivos de modelos")
    for nombre, cfg in RUTAS_MODELOS.items():
        existe = os.path.exists(cfg["ruta"])
        estado = "Disponible" if existe else "No encontrado"
        st.write(f"**{cfg['id']}**: {estado} (`{cfg['ruta']}`)")

archivo = st.file_uploader("Cargar imagen", type=["jpg", "jpeg", "png"])

if archivo is not None:
    imagen = Image.open(archivo)
    col_img, col_info = st.columns([1, 1.3])

    with col_img:
        st.image(imagen, caption="Imagen cargada", width=300)

    with col_info:
        st.write("**Dimensiones originales:**", f"{imagen.size[0]} x {imagen.size[1]} px")
        st.write("**Preprocesamiento:** RGB, redimensionada a `32 x 32` y normalizada en `[0.0, 1.0]`.")
        st.info(
            "Nota: Una confianza estimada alta no garantiza que la predicción sea correcta, "
            "especialmente en imágenes de baja resolución o distintas al dominio de CIFAR-10."
        )

    if st.button("Clasificar imagen", type="primary"):
        datos = preprocesar_imagen(imagen)

        if modo_seleccion == "Comparar los 3 modelos":
            st.subheader("Comparación de los 3 modelos sobre la misma imagen")
            modelos_a_evaluar = list(RUTAS_MODELOS.keys())
        else:
            st.subheader("Resultado de la clasificación")
            modelos_a_evaluar = [modo_seleccion]

        resultados = [ejecutar_inferencia(m, datos) for m in modelos_a_evaluar]

        cols = st.columns(len(resultados))
        for col, res in zip(cols, resultados):
            with col:
                if not res["disponible"]:
                    st.warning(res["error"])
                else:
                    st.markdown(f"### {res['modelo_label']}")
                    st.write(f"**ID del modelo:** `{res['id_modelo']}`")
                    st.metric("Categoría predicha", f"{res['idx_clase']} - {res['categoria']}")
                    st.metric("Confianza estimada", f"{res['confianza']:.2%}")
                    st.metric("Latencia de inferencia", f"{res['latencia_ms']:.2f} ms")

                    top3_idx = np.argsort(res["probs"])[::-1][:3]
                    st.write("**Top 3 probabilidades:**")
                    for i in top3_idx:
                        st.write(f"- {CLASES_CIFAR10[i]} (clase {i}): {res['probs'][i]:.2%}")
