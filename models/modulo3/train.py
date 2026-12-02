"""Paso 6. Entrena el recomendador de dos torres final y lo guarda para la app y las figuras.

Uso:
  python models/modulo3/train.py                                   # config.yaml
  python models/modulo3/train.py --config models/modulo3/outputs/search/mejor_config.yaml
  python models/modulo3/train.py --set model.emb_dim=64 train.loss=bpr train.lr=0.001
  python models/modulo3/train.py --demo                            # pocas épocas

Salida: outputs/runs/dos_torres/{modelo.pt, config.yaml, historia.csv, metricas.json,
        por_usuario.csv, por_usuario_nuevos.csv, top.npy, top_nuevos.npy}
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import yaml

from common import base_parser, cargar_datos, cargar_splits, load_config, out_dir, save_json, set_seed
from evaluacion import evaluar
from modelos import Codificador, DosTorres


def entrenar(cfg: dict, seed: int, sp=None, cod=None, log=False):
    if sp is None:
        usuarios, items, _ = cargar_datos(cfg)
        sp, cod = cargar_splits(cfg), Codificador(usuarios, items)
    set_seed(seed)
    return DosTorres(cod, cfg, seed=seed).fit(sp["train"], sp["val"], log=log), sp, cod


def run(cfg: dict, log: bool = True) -> dict:
    t0 = time.time()
    m, sp, cod = entrenar(cfg, cfg["seed"], log=log)
    rdir = out_dir(cfg, "runs", "dos_torres")
    m.guardar(rdir / "modelo.pt")
    with open(rdir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, allow_unicode=True, sort_keys=False)
    pd.DataFrame(m.historia).to_csv(rdir / "historia.csv", index=False)
    res = {}
    for conj, suf in [("val", "_val"), ("test", ""), ("test_nuevos", "_nuevos")]:
        r = evaluar(m, cfg, sp, conj)
        res[conj] = r["resumen"]
        if conj != "val":
            r["por_usuario"].to_csv(rdir / f"por_usuario{suf}.csv", index=False)
            np.save(rdir / f"top{suf}.npy", r["top"])
    res.update({"parametros_entrenables": m.n_parametros, "mejor_epoca": getattr(m, "mejor_epoca", None),
                "epocas_corridas": len(m.historia), "tiempo_s": time.time() - t0})
    save_json(res, rdir / "metricas.json")
    k = cfg["eval"]["k"]
    print(f"Parámetros entrenables: {m.n_parametros:,} · mejor época {res['mejor_epoca']} "
          f"de {res['epocas_corridas']} · {res['tiempo_s']:.1f} s")
    for conj in ["val", "test", "test_nuevos"]:
        r = res[conj]
        print(f"{conj:12s} P@{k}={r[f'precision@{k}']:.4f} R@{k}={r[f'recall@{k}']:.4f} "
              f"NDCG@{k}={r[f'ndcg@{k}']:.4f} cobertura={r[f'cobertura@{k}']:.3f} gini={r[f'gini@{k}']:.3f}")
    print(f"Modelo guardado en {rdir/'modelo.pt'}")
    return res


def main():
    args = base_parser(__doc__).parse_args()
    run(load_config(args))


if __name__ == "__main__":
    main()
