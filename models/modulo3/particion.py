"""Paso 3. Partición en entrenamiento, validación, prueba y usuarios nuevos (sin fuga).

Uso:
  python models/modulo3/particion.py [--set split.frac_usuarios_nuevos=0.2]

Por qué no se parte por tiempo: VisitDate solo toma 3 valores, asignados en ciclo según HistoryID
(ver preparar.py), y las reseñas no tienen fecha. Una partición "temporal" sería arbitraria.

Esquema (semilla fija):
  1. Usuarios nuevos: una fracción de usuarios con interacciones se aparta COMPLETA (test_nuevos).
     Simula clientes sin historial: el modelo solo conoce su perfil (preferencias, género, grupo).
  2. Resto de usuarios, leave-one-out aleatorio:
       >= 2 interacciones -> 1 a prueba;  >= 3 -> además 1 a validación;  el resto a entrenamiento.
  Ninguna interacción de validación o prueba está en entrenamiento (se verifica al final).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import base_parser, cargar_datos, load_config, out_dir, save_json


def particionar(cfg: dict, inter: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg["seed"])
    usuarios = np.sort(inter["UserID"].unique())
    n_nuevos = int(round(cfg["split"]["frac_usuarios_nuevos"] * len(usuarios)))
    nuevos = set(rng.choice(usuarios, n_nuevos, replace=False).tolist())

    partes = {"train": [], "val": [], "test": [], "test_nuevos": []}
    for uid, g in inter.groupby("UserID", sort=True):
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        if uid in nuevos:
            partes["test_nuevos"].append(g)
            continue
        n = len(g)
        if n >= 2:
            partes["test"].append(g.iloc[:1])
        if n >= 3:
            partes["val"].append(g.iloc[1:2])
        partes["train"].append(g.iloc[(2 if n >= 3 else 1 if n >= 2 else 0):])
    out = {k: pd.concat(v, ignore_index=True)[["UserID", "item", "rating"]] for k, v in partes.items()}
    verificar(out)
    return out


def verificar(sp: dict):
    par = lambda d: set(zip(d["UserID"], d["item"]))  # noqa: E731
    tr = par(sp["train"])
    assert not tr & par(sp["val"]), "fuga: pares de validación en entrenamiento"
    assert not tr & par(sp["test"]), "fuga: pares de prueba en entrenamiento"
    assert not par(sp["val"]) & par(sp["test"]), "fuga: pares de prueba en validación"
    usados = set(sp["train"]["UserID"]) | set(sp["val"]["UserID"]) | set(sp["test"]["UserID"])
    assert not usados & set(sp["test_nuevos"]["UserID"]), "fuga: usuario nuevo con datos de entrenamiento"
    assert set(sp["test"]["UserID"]) <= set(sp["train"]["UserID"]), "usuario de prueba sin entrenamiento"


def run(cfg: dict, verbose: bool = True) -> dict:
    _, items, inter = cargar_datos(cfg)
    sp = particionar(cfg, inter)
    sdir = out_dir(cfg, "splits")
    for k, v in sp.items():
        v.to_csv(sdir / f"{k}.csv", index=False)
    resumen = {k: {"interacciones": int(len(v)), "usuarios": int(v["UserID"].nunique()),
                   "items": int(v["item"].nunique())} for k, v in sp.items()}
    n_tr = sp["train"].groupby("UserID").size()
    resumen["usuarios_prueba_por_n_train"] = {str(k): int(v) for k, v in
                                              n_tr.loc[sp["test"]["UserID"]].value_counts().sort_index().items()}
    resumen["items_prueba_nunca_vistos_en_train"] = int((~sp["test"]["item"].isin(sp["train"]["item"])).sum())
    resumen["verificacion_sin_fuga"] = "ok: ningún par usuario-destino de val/prueba está en entrenamiento; " \
                                       "ningún usuario nuevo aparece en entrenamiento"
    save_json(resumen, sdir / "resumen_particion.json")
    if verbose:
        for k, v in resumen.items():
            print(k, v)
    return sp


def main():
    args = base_parser(__doc__).parse_args()
    run(load_config(args))


if __name__ == "__main__":
    main()
