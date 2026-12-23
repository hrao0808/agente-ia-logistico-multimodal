import streamlit as st
from ddgs import DDGS
import ollama
from faster_whisper import WhisperModel
from ultralytics import YOLO #<--- Nuevo motor de Vision Artificial
from PIL import Image         #<--- nuevo Manejo de Imagenes

st.set_page_config(page_title="Plataforma IA Multimodal", page_icon="🚀", layout="wide")
st.title("🚀 Plataforma de Inteligencia Artificial Multimodal")

# Cargamos los modelos en caché para que tu Mac los ejecute al instante
@st.cache_resource
def cargar_modelos():
    voz = WhisperModel("base", device="cpu", compute_type="int8")
    vision = YOLO("yolov8n.pt") #Descarga automoaticamente el modelo nano (~6 MB)
    return voz, vision

modelo_voz, modelo_vission = cargar_modelos()

# Nuevo creamos 2 pestañas en la interfaz web
tab1, tab2 = st.tabs(["🎙️ Agente Voz & Web", "👁️ Vision Artificial (Conteo)"])

# --- PESTAÑA 1: TU AGENTE ANTERIOR ---
with tab1:
    st.subheader("Cosulta Operativa por Voz o por Texto")
    audio_grabado = st.audio_input("🎤 Graba tu consula:")
    consulta_texto = st.text_input("0 escribela aqui:", placeholder="Ej. Clima en CDMX hoy")

    consulta_final = ""
    if audio_grabado:
        segmentos, _ = modelo_voz.transcribe(audio_grabado, lenguage="es")
        consulta_final = " ".join([seg.text for seg in segmentos])
        st.info(f"🗣️ **Escuché:** {consulta_final}")
    elif consulta_texto:
        consulta_final = consulta_texto

    if st.button("Ejecutar Agente") or audio_grabado:
        if consulta_final:
            with st.spinner("Analizando con Qwen 2.5..."):
                resultados = DDGS().text(consulta_final, max_results=3)
                contexto = "\n".join([f"- {r['title']}: {r['body']}" for r in resultados])
                resp = ollama.chat(model='qwen2.5', messsages=[
                    {'role': 'user', 'content': f"Analiza estos datos sobre '{consulta_final}' y da un diagnostico breve:\n{contexto}"}
                ])
                st.success(resp['message']['content'])

# --- PESTAÑA 2: VISION ARTIFICIAL ---
with tab2:
    st.subheader("Inspector Visual de Objetos (YOLOv8 Local)")
    archivo_imagen = st.file_uploader("Sube una fotov(escritorio, almacen, cajas, calle...)", type=["jpg", "jpeg", "png"])

    if archivo_imagen:
        imagen = Image.open(archivo_imagen)

        with st.spinner("Detectando objetos en la imagen..."):
            #Ejecutamos la deteccuib de objetos
            resultados_vision = modelo_vission(imagen)

            #Dibujamos los recuadros sobre la imagen original
            imagen_anotada = resultados_vision[0].plot()

            #Mostramos la imagen original y la procesada lado a lado
            col1, col2 = st.columns(2)
            with col1:
                st.image(imagen, caption="Imagen Original", use_container_width=True)
            with col2:
                # Convertimos de BGR (OpenCV) A RGB para que los colores se vean bien
                st.image(imagen_anotada[:, :, ::-1], caption="Deteccion IA (YOLOv8)", use_container_width=True)

            # Contamos cuantos objetos encontro en total
            total_objetos = len(resultados_vision[0].boxes)
            st.metric(label="Total de objetos detectados", value=total_objetos)

            clases_detectadas = resultados_vision[0].boxes.cls

            for numero in clases_detectadas:
                id_objeto = int(numero)
                nombre_objeto = modelo_vission.names[id_objeto]
                st.write(f"- Detectado: **{nombre_objeto}**")