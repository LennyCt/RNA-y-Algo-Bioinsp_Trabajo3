"""Métricas de pronóstico: MAE, RMSE, MASE, cobertura y pérdida cuantílica.

  MAE  = (1/n) Σ |y - ŷ|
  RMSE = sqrt((1/n) Σ (y - ŷ)²)
  MASE = MAE / Q,  Q = (1/(T-7)) Σ_{t=8..T} |y_t - y_{t-7}|  (ingenuo estacional en ENTRENAMIENTO;
         Hyndman y Koehler, 2006). MASE < 1: mejor que repetir la semana anterior dentro de muestra.
  Cobertura del cuantil τ = (1/n) Σ 1[y <= q̂_τ]   (ideal: τ)
  Pérdida cuantílica (pinball) ρ_τ(y, q̂) = max(τ (y - q̂), (τ - 1)(y - q̂))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRAMOS = [(1, 7, "1-7"), (8, 14, "8-14"), (15, 30, "15-30")]


def pinball(y, q, tau):
    d = np.asarray(y) - np.asarray(q)
    return np.maximum(tau * d, (tau - 1) * d)


def _basicas(g: pd.DataFrame, tau: float, escala: float | None = None) -> dict:
    e = g["y"] - g["media"]
    out = {"MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
           "cobertura": float((g["y"] <= g["p90"]).mean()),
           "pinball": float(pinball(g["y"], g["p90"], tau).mean()), "n": int(len(g))}
    if escala is not None:
        out["MASE"] = out["MAE"] / escala
        out["pinball_escalada"] = out["pinball"] / escala
    return out


def evaluar(pred: pd.DataFrame, escala_mase: dict[str, float], tau: float) -> dict:
    """pred: tabla larga (modelo, ruta, h, y, media, p90, valido). Devuelve tablas por ruta,
    agregadas, por tramo de horizonte y por día de horizonte."""
    p = pred[pred["valido"] == 1].copy() if "valido" in pred else pred.copy()
    p["tramo"] = pd.cut(p["h"], [0, 7, 14, 30], labels=[t[2] for t in TRAMOS])

    por_ruta = pd.DataFrame([{"ruta": r, **_basicas(g, tau, escala_mase[r])}
                             for r, g in p.groupby("ruta")])
    # Agregado 1: promedio de las rutas (cada ruta pesa igual; MASE comparable entre rutas)
    prom = por_ruta[["MAE", "RMSE", "MASE", "cobertura", "pinball", "pinball_escalada"]].mean().to_dict()
    # Agregado 2: demanda total de las rutas analizadas (suma por fecha y origen)
    tot = p.groupby(["origen_fecha", "h"])[["y", "media", "p90"]].sum().reset_index()
    total = _basicas(tot, tau)

    def por(col):
        filas = []
        for (r, v), g in p.groupby(["ruta", col], observed=True):
            filas.append({"ruta": r, col: v, **_basicas(g, tau, escala_mase[r])})
        t = pd.DataFrame(filas)
        return t.groupby(col, observed=True)[["MAE", "RMSE", "MASE", "cobertura", "pinball"]].mean().reset_index()

    return {"por_ruta": por_ruta, "promedio_rutas": prom, "total_rutas": total,
            "por_tramo": por("tramo"), "por_h": por("h")}


def resumen_plano(res: dict) -> dict:
    """Diccionario plano para json / tablas comparativas."""
    out = {f"{k}": v for k, v in res["promedio_rutas"].items()}
    out.update({f"total_{k}": v for k, v in res["total_rutas"].items() if k != "n"})
    for _, fila in res["por_tramo"].iterrows():
        out[f"MASE_h{fila['tramo']}"] = fila["MASE"]
        out[f"MAE_h{fila['tramo']}"] = fila["MAE"]
    return out
