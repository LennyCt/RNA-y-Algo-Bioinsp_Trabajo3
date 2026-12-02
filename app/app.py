"""Aplicación web: integra los tres módulos con los modelos GUARDADOS (no reentrena nada).

Levantarla (desde la raíz del repositorio, con el entorno activado):
  streamlit run app/app.py
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aislamiento import RAIZ, Modulo  # noqa: E402

st.set_page_config(page_title="Sistema inteligente de transporte", page_icon="🚌", layout="wide")

ENLACES = yaml.safe_load((RAIZ / "app" / "enlaces.yaml").read_text(encoding="utf-8"))
MUNICIPIOS = {"11001": "Bogotá", "50001": "Villavicencio", "66001": "Pereira", "63001": "Armenia",
              "05001": "Medellín", "05615": "Rionegro", "63401": "La Tebaida"}
CLASES_ES = {"other_activities": "Otras actividades", "safe_driving": "Conducción segura",
             "talking_phone": "Hablando por teléfono", "texting_phone": "Escribiendo en el teléfono",
             "turning": "Girando"}
PREF_ES = {"Beaches": "Playas", "Historical": "Historia", "Nature": "Naturaleza", "Adventure": "Aventura",
           "City": "Ciudad"}


def nombre_ruta(r: str) -> str:
    o, d = r.split("-")
    return f"{MUNICIPIOS.get(o, o)} → {MUNICIPIOS.get(d, d)}"


def enlace(nombre: str, url: str) -> str:
    return f"[{nombre}]({url})" if url and url != "PENDIENTE" else f"{nombre} (pendiente)"


# ============================================================ carga de modelos (una sola vez)
@st.cache_resource(show_spinner="Cargando el modelo de demanda…")
def modulo1():
    m = Modulo("modulo1", ["common", "inferencia", "operacion"])
    with m.activo():
        args = m["common"].base_parser("app").parse_args([])
        cfg = m["common"].load_config(args)
        modelo = m["inferencia"].cargar_modelo("mlp", cfg)
        pred = m["inferencia"].pronosticar(modelo)
    datos = RAIZ / "models" / "modulo1" / "outputs" / "datos"
    serie = pd.read_parquet(datos / "series_diarias.parquet")
    clases = pd.read_csv(datos / "rutas.csv", dtype={"ruta": str}).set_index("ruta")["clase_dominante"].to_dict()
    return m, cfg, pred, serie, clases


@st.cache_resource(show_spinner="Cargando el modelo de imágenes…")
def modulo2():
    m = Modulo("modulo2", ["common", "inferencia"])
    path = RAIZ / "models" / "modulo2" / "outputs" / "runs" / "finetune" / "modelo.pt"
    with m.activo():
        cfg = m["common"].load_config(m["common"].base_parser("app").parse_args([]))
        modelo, clases, size, dev = m["inferencia"].load_model(path, "cpu")
    return m, cfg, modelo, clases, size, dev


@st.cache_resource(show_spinner="Cargando el recomendador…")
def modulo3():
    m = Modulo("modulo3", ["common", "inferencia"])
    with m.activo():
        rec = m["inferencia"].Recomendador()
    return m, rec


# ============================================================ páginas
def pagina_inicio():
    st.title("🚌 Sistema inteligente para una empresa de transporte")
    st.markdown(
        "Tres modelos de redes neuronales que apoyan decisiones de la operación de una empresa de "
        "transporte intermunicipal de pasajeros en Colombia. Elija un módulo en el menú de la izquierda.")
    c1, c2, c3 = st.columns(3)
    c1.subheader("📈 Demanda y operación")
    c1.write("Pronóstico de pasajeros a 30 días por ruta y cuántos vehículos y conductores se necesitan.")
    c2.subheader("📷 Conducción distractiva")
    c2.write("Detecta en una foto de la cabina si el conductor está distraído y explica qué miró el modelo.")
    c3.subheader("🧭 Recomendación de destinos")
    c3.write("Sugiere destinos de turismo en India según el historial o las preferencias del cliente.")
    st.divider()
    st.markdown("**Documentación**")
    st.markdown("- " + enlace("Reporte técnico", ENLACES.get("reporte")))
    st.markdown("- " + enlace("Repositorio con el código", ENLACES.get("repositorio")))
    st.markdown("- " + enlace("Video promocional", ENLACES.get("video_promocional")))
    for n, u in (ENLACES.get("videos_individuales") or {}).items():
        st.markdown("- " + enlace(f"Video de contribución: {n}", u))
    st.caption("Los modelos se cargan ya entrenados desde el repositorio: la aplicación no reentrena nada.")


def pagina_demanda():
    st.title("📈 Demanda y operación")
    try:
        m, cfg, pred, serie, clases = modulo1()
    except Exception as e:  # noqa: BLE001
        st.error(f"No se pudo cargar el modelo del módulo 1: {e}")
        return
    rutas = list(dict.fromkeys(pred["ruta"]))
    with st.sidebar:
        st.header("Parámetros operativos")
        ruta = st.selectbox("Ruta", rutas, format_func=nombre_ruta)
        cuantil = st.radio("Demanda usada para dimensionar", ["p90", "media"],
                           format_func=lambda x: "Percentil 90 (conservador)" if x == "p90" else "Media",
                           help="Con el P90 la flota alcanza en 9 de cada 10 días.")
        op = cfg["operacion"]
        ocup = st.slider("Ocupación objetivo de cada vehículo", 0.50, 1.00, float(op["ocupacion_objetivo"]), 0.05)
        horas = st.slider("Horas de operación al día", 8, 24, int(op["horas_operacion"]))
        jornada = st.slider("Jornada máxima de conducción (h/día)", 6, 12,
                            int(op["conductores"]["jornada_max_dia_h"]))
        aus = st.slider("Ausentismo de conductores", 0.0, 0.20, float(op["conductores"]["ausentismo"]), 0.01)
    c = copy.deepcopy(cfg)
    c["operacion"].update({"ocupacion_objetivo": ocup, "horas_operacion": horas})
    c["operacion"]["conductores"].update({"jornada_max_dia_h": jornada, "ausentismo": aus})
    with m.activo():
        op_mod = m["operacion"]
        inv = m["common"].ruta_inversa(ruta)
        p = pred[pred.ruta.isin([ruta, inv])]
        dim = op_mod.dimensionar(p, c, cuantil, clases=clases)
        plantilla = op_mod.plantilla_conductores(dim, c)
        p_ruta = op_mod.parametros_ruta(c, ruta, clases.get(ruta))

    st.subheader(f"{nombre_ruta(ruta)}: pronóstico de pasajeros a 30 días")
    hist = serie[serie.ruta == ruta].sort_values("fecha").tail(90)[["fecha", "pasajeros"]]
    fut = pred[pred.ruta == ruta][["fecha", "media", "p90"]]
    base = alt.Chart(fut).encode(x=alt.X("fecha:T", title="fecha"))
    banda = base.mark_area(opacity=0.25, color="#4C72B0").encode(
        y=alt.Y("media:Q", title="pasajeros por día"), y2="p90:Q")
    linea = base.mark_line(color="#4C72B0").encode(y="media:Q", tooltip=["fecha:T", "media:Q", "p90:Q"])
    lp90 = base.mark_line(color="#4C72B0", strokeDash=[4, 3]).encode(y="p90:Q")
    obs = alt.Chart(hist).mark_line(color="#555555").encode(x="fecha:T", y="pasajeros:Q",
                                                            tooltip=["fecha:T", "pasajeros:Q"])
    st.altair_chart((obs + banda + linea + lp90).properties(height=320), use_container_width=True)
    st.caption("Gris: pasajeros observados (últimos 90 días). Azul: pronóstico medio; la banda llega hasta el "
               "percentil 90 (línea discontinua). Modelo: MLP global guardado en el repositorio.")

    d = dim.copy()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Vehículos (día más cargado)", int(d["vehiculos"].max()))
    k2.metric("Vehículos (promedio)", f"{d['vehiculos'].mean():.1f}")
    k3.metric("Conductores en servicio (máx.)", int(d["conductores_en_servicio"].max()))
    k4.metric("Plantilla de conductores", plantilla)
    st.caption(f"Clase de vehículo: {p_ruta['clase']} de {p_ruta['capacidad']:.0f} puestos · tiempo de viaje "
               f"{p_ruta['tiempo_viaje_h']} h · {d['vueltas_por_vehiculo'].iloc[0]:.2f} vueltas por vehículo al día.")
    tabla = d[["fecha", "demanda_ida", "demanda_regreso", "despachos_ida", "despachos_regreso", "vehiculos",
               "conductores_en_servicio"]].rename(columns={
                   "demanda_ida": "pasajeros ida", "demanda_regreso": "pasajeros regreso",
                   "despachos_ida": "despachos ida", "despachos_regreso": "despachos regreso",
                   "conductores_en_servicio": "conductores"})
    tabla["fecha"] = pd.to_datetime(tabla["fecha"]).dt.date
    with st.expander("Ver el plan día por día"):
        st.dataframe(tabla.round(0), hide_index=True, use_container_width=True)


def pagina_conduccion():
    st.title("📷 Conducción distractiva")
    try:
        m, cfg, modelo, clases, size, dev = modulo2()
    except Exception as e:  # noqa: BLE001
        st.error(f"No se pudo cargar el modelo del módulo 2: {e}")
        return
    from PIL import Image
    alerta_cfg = cfg["alert"]
    with st.sidebar:
        st.header("Alerta")
        umbral = st.slider("Umbral de alerta", 0.05, 0.95, float(alerta_cfg["threshold"]), 0.05,
                           help="Se alerta si la probabilidad de las clases de distracción supera el umbral.")
    sin_alerta = set(alerta_cfg["no_alert_classes"])
    st.write("Suba una foto de la cabina tomada desde el lado del conductor, o pruebe con un ejemplo de prueba.")
    archivo = st.file_uploader("Imagen (JPG o PNG)", type=["jpg", "jpeg", "png"])
    ejemplos = _ejemplos_m2()
    ej = st.selectbox("…o elija un ejemplo del conjunto de prueba", ["(ninguno)"] + list(ejemplos),
                      format_func=lambda k: k if k == "(ninguno)" else f"{k} (real: {CLASES_ES[ejemplos[k][1]]})")
    img = None
    if archivo is not None:
        img = Image.open(archivo)
    elif ej != "(ninguno)":
        img = Image.open(ejemplos[ej][0])
    if img is None:
        return
    with m.activo():
        prob, cam = m["inferencia"].predict_image(modelo, img, size, dev)
        sobre = m["inferencia"].overlay(img, cam)
    i = int(np.argmax(prob))
    p_alerta = float(sum(p for c, p in zip(clases, prob) if c not in sin_alerta))
    c1, c2 = st.columns(2)
    c1.image(img, caption="Imagen", use_container_width=True)
    c2.image(sobre, caption="Mapa Grad-CAM: zonas que más pesaron en la clase asignada", use_container_width=True)
    if p_alerta >= umbral:
        st.error(f"🚨 ALERTA: probabilidad de distracción {p_alerta:.2f} ≥ umbral {umbral:.2f}")
    else:
        st.success(f"✅ Sin alerta: probabilidad de distracción {p_alerta:.2f} < umbral {umbral:.2f}")
    st.markdown(f"**Clase asignada:** {CLASES_ES.get(clases[i], clases[i])} ({prob[i]:.1%})")
    df = pd.DataFrame({"clase": [CLASES_ES.get(c, c) for c in clases], "probabilidad": prob,
                       "dispara alerta": ["no" if c in sin_alerta else "sí" for c in clases]})
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("probabilidad:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("clase:N", sort="-x", title=""),
        color=alt.Color("dispara alerta:N", scale=alt.Scale(domain=["sí", "no"], range=["#C44E52", "#55A868"])),
        tooltip=["clase", alt.Tooltip("probabilidad:Q", format=".3f")]).properties(height=200),
        use_container_width=True)
    st.caption("“Conducción segura” y “Girando” no disparan alerta (girar es una maniobra normal).")


@st.cache_data
def _ejemplos_m2(n_por_clase: int = 2) -> dict:
    out2 = RAIZ / "models" / "modulo2" / "outputs"
    try:
        sp = pd.read_csv(out2 / "splits" / "split.csv")
    except FileNotFoundError:
        return {}
    sp = sp[sp["split"] == "test"]          # solo imágenes que el modelo nunca vio al entrenar
    res = {}
    for c, g in sp.groupby("label"):
        for _, r in g.sample(min(n_por_clase, len(g)), random_state=0).iterrows():
            p = out2 / "imagenes_256" / r["path"]
            if p.exists():
                res[Path(r["path"]).name] = (str(p), c)
    return res


def pagina_recomendacion():
    st.title("🧭 Recomendación de destinos de viaje")
    try:
        m, rec = modulo3()
    except Exception as e:  # noqa: BLE001
        st.error(f"No se pudo cargar el modelo del módulo 3: {e}")
        return
    st.info("Datos de demostración: el conjunto de Kaggle es sintético y sus interacciones son casi aleatorias, "
            "así que el modelo no supera a una recomendación al azar (ver sección 5 del reporte). La aplicación "
            "muestra cómo funcionaría el flujo con datos reales de la empresa.", icon="ℹ️")
    with st.sidebar:
        st.header("Recomendación")
        k = st.slider("Número de destinos (K)", 1, 20, 10)
        modo = st.radio("Cliente", ["existente", "nuevo"], format_func=lambda x: "Usuario existente"
                        if x == "existente" else "Crear un perfil nuevo")
    cols = ["posicion", "Name", "State", "Type", "BestTimeToVisit", "Popularity", "puntaje"]
    nombres = {"posicion": "#", "Name": "destino", "State": "estado", "Type": "tipo", "BestTimeToVisit": "temporada",
               "Popularity": "popularidad", "puntaje": "puntaje del modelo", "DestinationID": "id"}
    with m.activo():
        if modo == "existente":
            uid = st.selectbox("Usuario", rec.usuarios_existentes(), index=0)
            perfil = rec.usuarios.set_index("UserID").loc[uid]
            prefs = ", ".join(PREF_ES.get(p.strip(), p.strip()) for p in perfil["Preferences"].split(","))
            st.markdown(f"**Preferencias:** {prefs} · **Género:** {perfil['Gender']} · **Adultos:** "
                        f"{perfil['NumberOfAdults']} · **Niños:** {perfil['NumberOfChildren']}")
            st.subheader("Historial")
            h = rec.historial(uid).rename(columns={"item_key": "id", "Name": "destino", "Type": "tipo",
                                                   "rating": "calificación", "fuente": "fuente"})
            st.dataframe(h, hide_index=True, use_container_width=True)
            r = rec.para_usuario(uid, k)
        else:
            disp = m["inferencia"].PREFERENCIAS_DISPONIBLES
            elegidas = st.multiselect("Preferencias de viaje", disp, default=disp[:2],
                                      format_func=lambda p: PREF_ES.get(p, p))
            c1, c2, c3 = st.columns(3)
            genero = c1.selectbox("Género", ["Female", "Male"], format_func=lambda g: "Mujer" if g == "Female" else "Hombre")
            adultos = c2.selectbox("Adultos en el grupo", [1, 2], index=1)
            ninos = c3.selectbox("Niños en el grupo", [0, 1, 2])
            metodo = st.radio("Cómo recomendar", ["preferencias", "red"], horizontal=True,
                              format_func=lambda x: "Según sus preferencias (recomendado)" if x == "preferencias"
                              else "Red neuronal de dos torres",
                              help="Para clientes sin historial el reporte recomienda la regla por preferencias: "
                                   "empata con la red, es explicable y no necesita entrenamiento.")
            if not elegidas:
                st.warning("Elija al menos una preferencia.")
                return
            r = rec.para_perfil(elegidas, genero, adultos, ninos, k, metodo)
    st.subheader(f"Top {k} destinos recomendados")
    st.dataframe(r[[c for c in ["posicion", "DestinationID"] + cols[1:] if c in r.columns]].rename(columns=nombres)
                 .round({"popularidad": 2, "puntaje del modelo": 3}), hide_index=True, use_container_width=True)


PAGINAS = {"Inicio": pagina_inicio, "Demanda y operación": pagina_demanda,
           "Conducción distractiva": pagina_conduccion, "Recomendación de destinos": pagina_recomendacion}
with st.sidebar:
    pagina = st.radio("Módulo", list(PAGINAS))
    st.divider()
PAGINAS[pagina]()
