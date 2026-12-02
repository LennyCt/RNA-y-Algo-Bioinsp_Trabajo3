"""Paso 5. Búsqueda aleatoria de hiperparámetros del recomendador de dos torres.

Uso:
  python models/modulo3/busqueda.py [--set search.n_trials=50]

Método: búsqueda aleatoria (Bergstra y Bengio, 2012) sobre `search.space`, seleccionando por NDCG@K
de validación. Se eligió aleatoria y no en malla porque el espacio tiene 9 dimensiones (5.832
combinaciones) y pocas de ellas importan; con un presupuesto fijo la búsqueda aleatoria explora más
valores distintos de cada dimensión.

Salida: outputs/search/{resultados.csv, mejor_config.yaml, presupuesto.json} y figura m3_busqueda.png
"""
from __future__ import annotations

import copy
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from common import (base_parser, cargar_datos, cargar_splits, fig_dir, fig_name, load_config, out_dir,
                    save_json, set_by_path)
from modelos import Codificador
from train import entrenar


def run(cfg: dict) -> dict:
    usuarios, items, _ = cargar_datos(cfg)
    sp, cod = cargar_splits(cfg), Codificador(usuarios, items)
    sdir = out_dir(cfg, "search")
    rnd = random.Random(cfg["search"]["seed"])
    espacio = cfg["search"]["space"]
    filas, hps, t_total = [], [], time.time()
    for t in range(cfg["search"]["n_trials"]):
        c = copy.deepcopy(cfg)
        hp = {k: rnd.choice(v) for k, v in espacio.items()}
        for k, v in hp.items():
            set_by_path(c, k, v)
        t0 = time.time()
        m, _, _ = entrenar(c, cfg["seed"], sp, cod)
        h = pd.DataFrame(m.historia)
        mejor = h.loc[h["epoca"] == m.mejor_epoca].iloc[0]
        hps.append(hp)
        fila = {"trial": t, **{k: str(v) for k, v in hp.items()},
                "ndcg_val": float(mejor["ndcg_val"]), "loss_val": float(mejor["loss_val"]),
                "mejor_epoca": int(m.mejor_epoca), "parametros": m.n_parametros, "tiempo_s": time.time() - t0}
        filas.append(fila)
        print(f"[{t+1}/{cfg['search']['n_trials']}] ndcg_val={fila['ndcg_val']:.4f} {hp}")
    df = pd.DataFrame(filas).sort_values("ndcg_val", ascending=False)
    df.to_csv(sdir / "resultados.csv", index=False)

    mejor_cfg = copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")})
    for k, v in hps[int(df.iloc[0]["trial"])].items():      # valores originales (no el texto del CSV)
        set_by_path(mejor_cfg, k, v)
    with open(sdir / "mejor_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(mejor_cfg, f, allow_unicode=True, sort_keys=False)
    pres = {"metodo": "búsqueda aleatoria", "configuraciones": len(df), "tiempo_total_s": time.time() - t_total,
            "mejor": df.iloc[0].to_dict()}
    save_json(pres, sdir / "presupuesto.json")

    # figura: NDCG de validación de cada configuración, coloreada por la pérdida
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    orden = df.sort_values("trial")
    colores = {"bce": "#4C72B0", "bpr": "#DD8452", "softmax": "#55A868"}
    ax[0].scatter(orden["trial"], orden["ndcg_val"], c=orden["train.loss"].map(colores), s=40)
    for l, c in colores.items():
        ax[0].scatter([], [], c=c, label=l)
    ax[0].legend(title="pérdida")
    ax[0].set(title="Búsqueda aleatoria: NDCG@K de validación", xlabel="configuración", ylabel="NDCG@K (val)")
    sd = df.assign(e=df["model.emb_dim"].astype(int)).groupby("e")["ndcg_val"].agg(["mean", "std", "count"])
    ax[1].errorbar(sd.index.astype(str), sd["mean"], yerr=sd["std"].fillna(0), fmt="o", capsize=4)
    ax[1].set(title="NDCG@K de validación según dimensión del embedding", xlabel="emb_dim", ylabel="NDCG@K (val)")
    fig.tight_layout(); fig.savefig(fig_dir(cfg) / fig_name(cfg, "busqueda.png"), dpi=150); plt.close(fig)
    print(f"Mejor configuración guardada en {sdir/'mejor_config.yaml'} (ndcg_val={df.iloc[0]['ndcg_val']:.4f})")
    return pres


def main():
    args = base_parser(__doc__).parse_args()
    run(load_config(args))


if __name__ == "__main__":
    main()
