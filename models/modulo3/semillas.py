"""Paso 7. 30 corridas independientes (semillas 0-29) de la red final y de los modelos de referencia.

Uso:
  python models/modulo3/semillas.py --config models/modulo3/outputs/search/mejor_config.yaml

Mismas particiones y preprocesamiento para todos. La semilla cambia la inicialización y el muestreo
de negativos (red), la inicialización (iALS), el sorteo (aleatorio) y el desempate de puntajes iguales.

Salida: outputs/semillas/{por_semilla.csv, resumen.csv}
"""
from __future__ import annotations

import time

import pandas as pd

from common import base_parser, cargar_datos, cargar_splits, load_config, load_json, out_dir, set_seed
from evaluacion import evaluar
from modelos import IALS, Aleatorio, Codificador, ContenidoPref, DosTorres, ItemKNN, Popularidad


def run(cfg: dict) -> pd.DataFrame:
    usuarios, items, _ = cargar_datos(cfg)
    sp, cod = cargar_splits(cfg), Codificador(usuarios, items)
    hp = load_json(out_dir(cfg, "referencia") / "resumen.json")["hp"]
    k = cfg["eval"]["k"]
    familias = {
        "Aleatorio": lambda s: Aleatorio(cod, cfg, seed=s),
        "Popularidad": lambda s: Popularidad(cod, cfg, seed=s),
        "Contenido (preferencias)": lambda s: ContenidoPref(cod, cfg, seed=s),
        "ItemKNN": lambda s: ItemKNN(cod, cfg, seed=s, **hp["itemknn"]),
        "iALS": lambda s: IALS(cod, cfg, seed=s, **hp["ials"]),
        "Dos torres (red neuronal)": lambda s: DosTorres(cod, cfg, seed=s),
    }
    filas = []
    semillas = range(cfg["seeds"]["start"], cfg["seeds"]["start"] + cfg["seeds"]["n"])
    for nombre, fab in familias.items():
        t0 = time.time()
        for s in semillas:
            set_seed(s)
            m = fab(s)
            m.fit(sp["train"], sp["val"]) if isinstance(m, DosTorres) else m.fit(sp["train"])
            fila = {"modelo": nombre, "semilla": s, "parametros": m.n_parametros}
            for conj in ["test", "test_nuevos"]:
                r = evaluar(m, cfg, sp, conj)["resumen"]
                suf = "" if conj == "test" else "_nuevos"
                for c in [f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"cobertura@{k}", f"gini@{k}",
                          f"ndcg@{k}_pocas", f"ndcg@{k}_muchas"]:
                    if c in r:
                        fila[c + suf] = r[c]
            filas.append(fila)
        print(f"{nombre}: {len(semillas)} semillas en {time.time()-t0:.1f} s")
    df = pd.DataFrame(filas)
    odir = out_dir(cfg, "semillas")
    df.to_csv(odir / "por_semilla.csv", index=False)
    metr = [c for c in df.columns if "@" in c]
    res = df.groupby("modelo", sort=False)[metr].agg(["mean", "std", "min", "max"])
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    res.insert(0, "parametros", df.groupby("modelo", sort=False)["parametros"].first())
    res.to_csv(odir / "resumen.csv")
    with pd.option_context("display.width", 220, "display.precision", 4):
        print(res[[f"ndcg@{k}_mean", f"ndcg@{k}_std", f"ndcg@{k}_min", f"ndcg@{k}_max",
                   f"recall@{k}_mean", f"ndcg@{k}_nuevos_mean", "parametros"]])
    return df


def main():
    args = base_parser(__doc__).parse_args()
    run(load_config(args))


if __name__ == "__main__":
    main()
