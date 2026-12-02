"""Paso 4. Modelos de referencia: aleatorio, popularidad, contenido, ItemKNN e iALS.

Uso:
  python models/modulo3/referencia.py [--set eval.k=5 referencia.ials.factores=[16,32]]

Los hiperparámetros de ItemKNN e iALS se eligen con búsqueda en malla sobre NDCG@K de validación;
el presupuesto (configuraciones y tiempo) queda en outputs/referencia/busqueda_*.csv para la
comparación justa con la red neuronal.

Salida: outputs/referencia/{resumen.json, metricas_test.csv, por_usuario_<modelo>.csv, top_<modelo>.npy}
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd

from common import base_parser, cargar_datos, cargar_splits, load_config, out_dir, save_json
from evaluacion import evaluar
from modelos import IALS, Aleatorio, Codificador, ContenidoPref, ItemKNN, Popularidad, ndcg_rapido


def malla(espacio: dict):
    claves = list(espacio)
    for valores in itertools.product(*[espacio[c] for c in claves]):
        yield dict(zip(claves, valores))


def buscar(cls, espacio, cod, cfg, sp, fijo=None):
    filas = []
    for hp in malla(espacio):
        hp = {**hp, **(fijo or {})}
        t0 = time.time()
        m = cls(cod, cfg, seed=cfg["seed"], **hp).fit(sp["train"])
        filas.append({**hp, "ndcg_val": ndcg_rapido(m, sp["val"], sp["train"], cfg["eval"]["k"]),
                      "tiempo_s": time.time() - t0})
    mejor = max(range(len(filas)), key=lambda i: filas[i]["ndcg_val"])
    hp_mejor = {k: v for k, v in filas[mejor].items() if k in espacio or k in (fijo or {})}
    return pd.DataFrame(filas).sort_values("ndcg_val", ascending=False), hp_mejor


def run(cfg: dict, verbose: bool = True) -> dict:
    usuarios, items, _ = cargar_datos(cfg)
    sp = cargar_splits(cfg)
    cod = Codificador(usuarios, items)
    rdir = out_dir(cfg, "referencia")
    rcfg = cfg["referencia"]
    budget = {}

    t0 = time.time()
    b_knn, hp_knn = buscar(ItemKNN, {"k_vecinos": rcfg["itemknn"]["k_vecinos"], "shrink": rcfg["itemknn"]["shrink"]},
                           cod, cfg, sp)
    b_knn.to_csv(rdir / "busqueda_itemknn.csv", index=False)
    budget["ItemKNN"] = {"configuraciones": len(b_knn), "tiempo_s": time.time() - t0, "mejor": hp_knn}
    t0 = time.time()
    b_als, hp_als = buscar(IALS, {"factores": rcfg["ials"]["factores"], "reg": rcfg["ials"]["reg"],
                                  "alpha": rcfg["ials"]["alpha"]}, cod, cfg, sp,
                           fijo={"iteraciones": rcfg["ials"]["iteraciones"]})
    b_als.to_csv(rdir / "busqueda_ials.csv", index=False)
    budget["iALS"] = {"configuraciones": len(b_als), "tiempo_s": time.time() - t0, "mejor": hp_als}
    for n in ["Aleatorio", "Popularidad", "Contenido (preferencias)"]:
        budget[n] = {"configuraciones": 1, "tiempo_s": 0.0, "mejor": {}}

    modelos = {
        "aleatorio": Aleatorio(cod, cfg, seed=cfg["seed"]),
        "popularidad": Popularidad(cod, cfg, seed=cfg["seed"]),
        "contenido": ContenidoPref(cod, cfg, seed=cfg["seed"]),
        "itemknn": ItemKNN(cod, cfg, seed=cfg["seed"], **hp_knn),
        "ials": IALS(cod, cfg, seed=cfg["seed"], **hp_als),
    }
    filas, resultados = [], {}
    for clave, m in modelos.items():
        m.fit(sp["train"])
        for conj in ["test", "test_nuevos"]:
            r = evaluar(m, cfg, sp, conj)
            sufijo = "" if conj == "test" else "_nuevos"
            r["por_usuario"].to_csv(rdir / f"por_usuario_{clave}{sufijo}.csv", index=False)
            np.save(rdir / f"top_{clave}{sufijo}.npy", r["top"])
            np.save(rdir / f"usuarios{sufijo}.npy", r["usuarios"])
            filas.append({"modelo": m.nombre, "clave": clave, "conjunto": conj,
                          "parametros": m.n_parametros, **r["resumen"]})
        resultados[clave] = m
    tabla = pd.DataFrame(filas)
    tabla.to_csv(rdir / "metricas_test.csv", index=False)
    save_json({"presupuesto": budget, "hp": {"itemknn": hp_knn, "ials": hp_als}}, rdir / "resumen.json")
    if verbose:
        k = cfg["eval"]["k"]
        cols = ["modelo", "conjunto", f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"cobertura@{k}", f"gini@{k}"]
        with pd.option_context("display.width", 200, "display.precision", 4):
            print(tabla[cols].to_string(index=False))
        print("Mejores hiperparámetros:", {"itemknn": hp_knn, "ials": hp_als})
    return {"tabla": tabla, "modelos": resultados, "presupuesto": budget}


def main():
    args = base_parser(__doc__).parse_args()
    run(load_config(args))


if __name__ == "__main__":
    main()
