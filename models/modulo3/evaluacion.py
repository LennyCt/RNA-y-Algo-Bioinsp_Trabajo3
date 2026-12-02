"""Evaluación común a todos los modelos (mismas particiones, mismo enmascarado, mismas métricas)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from metricas import concentracion, enmascarar, metricas_por_usuario, top_k


def evaluar(modelo, cfg: dict, sp: dict, conjunto: str = "test", n_train_por_usuario=None) -> dict:
    """conjunto: 'val' | 'test' (usuarios conocidos) | 'test_nuevos' (arranque en frío).

    Devuelve {'por_usuario': DataFrame, 'top': matriz top-Kmax, 'usuarios': ids, 'resumen': dict}."""
    k_lista = sorted(set(cfg["eval"]["k_lista"]) | {cfg["eval"]["k"]})
    k_max = max(k_lista)
    rel = sp[conjunto]
    us = np.sort(rel["UserID"].unique())
    if conjunto == "test_nuevos":
        s = modelo.puntajes_perfil(modelo.cod.perfiles(us))
        vistos = rel.iloc[:0]
    else:
        s = modelo.puntajes(us)
        vistos = sp["train"] if conjunto == "val" else pd.concat([sp["train"], sp["val"]])
    s = enmascarar(s, us, vistos)
    top = top_k(s, k_max)
    pu = metricas_por_usuario(top, us, rel, k_lista)
    if n_train_por_usuario is None:
        n_train_por_usuario = sp["train"].groupby("UserID").size()
    pu["n_train"] = pu["UserID"].map(n_train_por_usuario).fillna(0).astype(int)
    pu["grupo"] = np.where(pu["n_train"] <= cfg["eval"]["umbral_pocas"], "pocas", "muchas")
    resumen = {c: float(pu[c].mean()) for c in pu.columns if "@" in c}
    pop = getattr(modelo, "pop_train", np.bincount(sp["train"]["item"], minlength=s.shape[1]))
    for k in k_lista:
        resumen.update(concentracion(top, s.shape[1], k, pop))
    for g, d in pu.groupby("grupo"):
        for c in [f"precision@{cfg['eval']['k']}", f"recall@{cfg['eval']['k']}", f"ndcg@{cfg['eval']['k']}"]:
            resumen[f"{c}_{g}"] = float(d[c].mean())
        resumen[f"n_usuarios_{g}"] = int(len(d))
    resumen["n_usuarios"] = int(len(pu))
    return {"por_usuario": pu, "top": top, "usuarios": us, "resumen": resumen}
