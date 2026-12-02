"""Paso 1. Lee los CSV originales de Kaggle, verifica su estructura y guarda la versión procesada.

Uso (desde la raíz del repositorio):
  python models/modulo3/preparar.py

Entrada: data/travel_recommendation/ con los 4 CSV del conjunto (Mehra, s. f., Kaggle).
Salida:  models/modulo3/outputs/datos/{usuarios,destinos,interacciones}.csv + resumen_datos.json
         (se versionan: el resto del módulo no necesita los CSV originales ni internet).

Por privacidad, los datos procesados NO guardan el nombre ni el correo de los usuarios.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import base_parser, load_config, resolve, save_json

ARCHIVOS = {
    "destinos": "Expanded_Destinations.csv",
    "usuarios": "Final_Updated_Expanded_Users.csv",
    "historial": "Final_Updated_Expanded_UserHistory.csv",
    "resenas": "Final_Updated_Expanded_Reviews.csv",
}


def leer_crudos(raw_dir):
    faltan = [f for f in ARCHIVOS.values() if not (raw_dir / f).exists()]
    if faltan:
        raise FileNotFoundError(
            f"Faltan archivos en {raw_dir}: {faltan}.\nDescarguen el ZIP de "
            "https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset y descomprímanlo ahí.")
    return {k: pd.read_csv(raw_dir / v) for k, v in ARCHIVOS.items()}


def verificaciones_estructura(c: dict) -> dict:
    """Patrones deterministas que delatan datos generados por programa (no observados)."""
    d, u, h, r = c["destinos"], c["usuarios"], c["historial"], c["resenas"]
    res = {}
    # 1) El nombre del destino es una función de DestinationID módulo 5
    res["destino_nombre_ciclo_5"] = bool((d.groupby(d["DestinationID"] % 5)["Name"].nunique() == 1).all())
    res["destino_lugares_distintos"] = int(d["Name"].nunique())
    res["destino_tipo_estado_temporada_determinados_por_nombre"] = bool(
        (d.groupby("Name")[["Type", "State", "BestTimeToVisit"]].nunique() == 1).all().all())
    # 2) Preferencias = función de UserID módulo 3
    res["usuario_preferencias_ciclo_3"] = bool((u.groupby(u["UserID"] % 3)["Preferences"].nunique() == 1).all())
    res["usuario_nombres_distintos"] = int(u["Name"].nunique())
    res["usuario_correos_distintos"] = int(u["Email"].nunique())
    res["usuario_correo_igual_a_nombre"] = bool(
        (u["Email"].str.split("@").str[0] == u["Name"].str.lower()).all())
    # 3) Fecha de visita = función de HistoryID módulo 3 (solo 3 fechas)
    res["historial_fechas_distintas"] = sorted(h["VisitDate"].unique().tolist())
    res["historial_fecha_ciclo_3"] = bool((h.groupby(h["HistoryID"] % 3)["VisitDate"].nunique() == 1).all())
    # 4) Texto de reseña = función de ReviewID módulo 3 (no depende del destino)
    res["resena_textos_distintos"] = sorted(r["ReviewText"].unique().tolist())
    res["resena_texto_ciclo_3"] = bool((r.groupby(r["ReviewID"] % 3)["ReviewText"].nunique() == 1).all())
    m = r.merge(d[["DestinationID", "Type"]], on="DestinationID")
    res["resenas_playa_en_destinos_no_playa"] = int(((m["ReviewText"] == "Loved the beaches!") & (m["Type"] != "Beach")).sum())
    # 5) Popularidad: 1.000 valores continuos en [7,5; 9,5], ~uniforme
    res["popularidad_min_max"] = [float(d["Popularity"].min()), float(d["Popularity"].max())]
    return res


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    raw_dir = resolve(cfg["paths"]["raw_dir"])
    ddir = resolve(cfg["paths"]["datos_dir"])
    ddir.mkdir(parents=True, exist_ok=True)
    c = leer_crudos(raw_dir)
    d, u, h, r = c["destinos"], c["usuarios"], c["historial"], c["resenas"]

    # --- calidad básica
    calidad = {k: {"filas": int(len(v)), "columnas": list(v.columns), "nulos": int(v.isna().sum().sum()),
                   "filas_duplicadas": int(v.duplicated().sum())} for k, v in c.items()}
    ids_u, ids_d = set(u["UserID"]), set(d["DestinationID"])
    for k in ["historial", "resenas"]:
        x = c[k]
        calidad[k]["usuarios_inexistentes"] = int((~x["UserID"].isin(ids_u)).sum())
        calidad[k]["destinos_inexistentes"] = int((~x["DestinationID"].isin(ids_d)).sum())
        calidad[k]["pares_repetidos"] = int(x.duplicated(["UserID", "DestinationID"]).sum())

    # --- tablas procesadas
    destinos = d[["DestinationID", "Name", "State", "Type", "Popularity", "BestTimeToVisit"]]
    usuarios = u[["UserID", "Preferences", "Gender", "NumberOfAdults", "NumberOfChildren"]]
    ih = h.rename(columns={"ExperienceRating": "rating", "VisitDate": "fecha"})[["UserID", "DestinationID", "rating", "fecha"]]
    ih["fuente"] = "historial"
    ir = r.rename(columns={"Rating": "rating", "ReviewText": "texto"})[["UserID", "DestinationID", "rating", "texto"]]
    ir["fuente"] = "resenas"
    inter = pd.concat([ih, ir], ignore_index=True)[["UserID", "DestinationID", "rating", "fuente", "fecha", "texto"]]

    destinos.to_csv(ddir / "destinos.csv", index=False)
    usuarios.to_csv(ddir / "usuarios.csv", index=False)
    inter.to_csv(ddir / "interacciones.csv", index=False)

    pares = inter.drop_duplicates(["UserID", "DestinationID"])
    n_u, n_d = len(usuarios), len(destinos)
    resumen = {
        "fuente": "Mehra, A. (s. f.). Travel Recommendation Dataset [Kaggle]",
        "calidad": calidad,
        "usuarios_registrados": n_u,
        "destinos_catalogo": n_d,
        "lugares_distintos": int(d["Name"].nunique()),
        "interacciones_filas": int(len(inter)),
        "interacciones_historial": int(len(ih)),
        "interacciones_resenas": int(len(ir)),
        "pares_usuario_destino_unicos": int(len(pares)),
        "pares_en_historial_y_resena": int(len(ih.merge(ir, on=["UserID", "DestinationID"]))),
        "usuarios_con_interacciones": int(pares["UserID"].nunique()),
        "destinos_con_interacciones": int(pares["DestinationID"].nunique()),
        "densidad_matriz": len(pares) / (n_u * n_d),
        "escala_calificacion": [int(inter["rating"].min()), int(inter["rating"].max())],
        "media_calificacion": float(inter["rating"].mean()),
        "estructura": verificaciones_estructura(c),
    }
    save_json(resumen, ddir / "resumen_datos.json")

    print(f"Usuarios: {n_u} · Destinos (IDs): {n_d} · Lugares distintos: {resumen['lugares_distintos']}")
    print(f"Interacciones: {len(inter)} filas ({len(ih)} historial + {len(ir)} reseñas) -> "
          f"{len(pares)} pares únicos usuario-destino")
    print(f"Densidad de la matriz usuario-destino: {resumen['densidad_matriz']:.5f} "
          f"({resumen['densidad_matriz']*100:.3f} %)")
    print("Señales de datos sintéticos:")
    for k, v in resumen["estructura"].items():
        print(f"  {k}: {v}")
    print(f"Guardado en {ddir}")


if __name__ == "__main__":
    main()
