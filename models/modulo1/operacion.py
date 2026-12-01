"""Modelo de dimensionamiento de flota y conductores (funciones puras; las usa negocio.py y la app).

Para un par de rutas A→B y B→A en el día d, con demanda pronosticada D (media o P90):
  despachos_AB = ⌈ D_AB / (C · ρ) ⌉            C = capacidad de la clase, ρ = ocupación objetivo
  ciclo        = 2 · (t_viaje + t_alistamiento) horas (ida y regreso)
  vueltas      = ⌊ H_op / ciclo ⌋  si H_op >= ciclo;  H_op / ciclo  si no (el ciclo dura más de un día)
  vehículos    = ⌈ max(despachos_AB, despachos_BA) / vueltas ⌉
     (cada vuelta lleva un despacho en cada sentido; el sentido más cargado manda. Si no hay
      serie de regreso, se supone simétrica.)
  horas de conducción por vehículo = vueltas · 2 · t_viaje
  conductores en servicio = vehículos · ⌈ horas de conducción por vehículo / jornada máxima diaria ⌉
  plantilla = ⌈ conductores en servicio (promedio de la semana más cargada) · 7 / días_efectivos / (1 - ausentismo) ⌉
     días_efectivos = min(días de trabajo por semana, jornada semanal máxima / jornada diaria máxima)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from common import ruta_inversa


def parametros_ruta(cfg: dict, ruta: str, clase_dominante: str | None = None) -> dict:
    op = cfg["operacion"]
    r = (op.get("rutas") or {}).get(ruta, {}) or {}
    clase = r.get("clase") or clase_dominante or "BUS"
    return {"clase": clase, "capacidad": float(r.get("capacidad", op["capacidad"][clase])),
            "tiempo_viaje_h": float(r.get("tiempo_viaje_h", op["tiempo_viaje_h_defecto"])),
            "alistamiento_h": float(op["alistamiento_h"]), "horas_operacion": float(op["horas_operacion"]),
            "ocupacion": float(op["ocupacion_objetivo"])}


def vueltas_por_dia(p: dict) -> float:
    ciclo = 2 * (p["tiempo_viaje_h"] + p["alistamiento_h"])
    return float(math.floor(p["horas_operacion"] / ciclo)) if p["horas_operacion"] >= ciclo else p["horas_operacion"] / ciclo


def despachos(demanda, p: dict):
    return np.ceil(np.maximum(np.asarray(demanda, dtype=float), 0) / (p["capacidad"] * p["ocupacion"]))


def pares(rutas: list[str]) -> list[tuple[str, str | None]]:
    vistos, out = set(), []
    for r in rutas:
        if r in vistos:
            continue
        inv = ruta_inversa(r)
        out.append((r, inv if inv in rutas else None))
        vistos.update({r, inv})
    return out


def dimensionar(pred: pd.DataFrame, cfg: dict, columna: str = "p90", factor: float = 1.0,
                clases: dict | None = None, ajustes: dict | None = None) -> pd.DataFrame:
    """pred: columnas ruta, fecha y `columna` (demanda). Devuelve una fila por par de rutas y día.
    ajustes: multiplicadores de parámetros para sensibilidad, p. ej. {"ocupacion": 1.1}."""
    cond = cfg["operacion"]["conductores"]
    clases = clases or {}
    filas = []
    for a, b in pares(list(dict.fromkeys(pred["ruta"]))):
        p = parametros_ruta(cfg, a, clases.get(a))
        for k, v in (ajustes or {}).items():
            p[k] = p[k] * v
        v = vueltas_por_dia(p)
        da = pred[pred.ruta == a].set_index("fecha")[columna] * factor
        db = pred[pred.ruta == b].set_index("fecha")[columna].reindex(da.index) * factor if b else da
        des_a, des_b = despachos(da, p), despachos(db.fillna(da), p)
        veh = np.ceil(np.maximum(des_a, des_b) / v)
        h_cond = v * 2 * p["tiempo_viaje_h"]
        cond_veh = math.ceil(h_cond / float(cond["jornada_max_dia_h"]))
        for f, x1, x2, n1, n2, vv in zip(da.index, da.to_numpy(), db.fillna(da).to_numpy(), des_a, des_b, veh):
            filas.append({"par": f"{a}|{b or 'simétrico'}", "fecha": f, "demanda_ida": x1, "demanda_regreso": x2,
                          "despachos_ida": n1, "despachos_regreso": n2, "vueltas_por_vehiculo": v,
                          "vehiculos": vv, "conductores_en_servicio": vv * cond_veh,
                          "clase": p["clase"], "capacidad": p["capacidad"]})
    return pd.DataFrame(filas)


def plantilla_conductores(dim: pd.DataFrame, cfg: dict) -> int:
    c = cfg["operacion"]["conductores"]
    dias_ef = min(float(c["dias_trabajo_semana"]), float(c["jornada_max_semana_h"]) / float(c["jornada_max_dia_h"]))
    diario = dim.groupby("fecha")["conductores_en_servicio"].sum().sort_index()
    semana_max = diario.rolling(7, min_periods=1).mean().max()
    return int(math.ceil(semana_max * 7 / dias_ef / (1 - float(c["ausentismo"]))))
