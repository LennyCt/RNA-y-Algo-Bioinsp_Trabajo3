"""Demostración del Módulo 3 en menos de 2 minutos, con un solo comando:

  python models/modulo3/demo.py
  python models/modulo3/demo.py --set eval.k=5 train.loss=bpr model.emb_dim=16

Corre el flujo completo en pequeño (partición, referencias, búsqueda de 3 configuraciones, red final,
3 semillas) usando los datos procesados versionados en outputs/datos/. Escribe en outputs/demo/ y no
toca los resultados completos. Al final muestra recomendaciones para un usuario existente y uno nuevo.
"""
from __future__ import annotations

import copy
import time

import pandas as pd
import yaml

from common import base_parser, load_config, out_dir


def main():
    t0 = time.time()
    p = base_parser(__doc__)
    args = p.parse_args()
    args.demo = True
    cfg = load_config(args)
    # malla reducida para las referencias en la demo
    cfg["referencia"]["ials"].update({"factores": [8, 16], "reg": [0.1], "alpha": [10], "iteraciones": 8})
    cfg["referencia"]["itemknn"].update({"k_vecinos": [20], "shrink": [0]})
    k = cfg["eval"]["k"]

    import particion, referencia, busqueda, train, semillas  # noqa: E401
    print("== 1. Partición sin fuga"); particion.run(cfg, verbose=False)
    print("== 2. Modelos de referencia"); referencia.run(cfg)
    print(f"== 3. Búsqueda aleatoria ({cfg['search']['n_trials']} configuraciones)"); busqueda.run(cfg)
    with open(out_dir(cfg, "search") / "mejor_config.yaml", encoding="utf-8") as f:
        mejor = yaml.safe_load(f)
    c2 = copy.deepcopy(cfg)
    c2["model"] = mejor["model"]
    c2["train"].update({kk: v for kk, v in mejor["train"].items() if kk != "epochs"})
    for o in args.set:                                   # lo pedido en la línea de comandos manda
        from common import apply_overrides
        c2 = apply_overrides(c2, [o])
    print("== 4. Red de dos torres final"); train.run(c2, log=False)
    print(f"== 5. {cfg['seeds']['n']} semillas por modelo"); ps = semillas.run(c2)

    print("\n== Resumen (prueba, media de semillas)")
    res = ps.groupby("modelo", sort=False)[[f"ndcg@{k}", f"recall@{k}", f"ndcg@{k}_nuevos"]].mean()
    print(res.round(4).to_string())
    print(f"Recall@{k} esperado al azar ≈ {k / 1000:.4f} (1 destino relevante entre ~1.000)")

    from inferencia import Recomendador
    r = Recomendador(c2, out_dir(c2, "runs", "dos_torres") / "modelo.pt")
    with pd.option_context("display.width", 200):
        print("\nUsuario 191 (existente):"); print(r.para_usuario(191, 5).to_string(index=False))
        print("\nUsuario nuevo (Beaches, Historical):")
        print(r.para_perfil(["Beaches", "Historical"], k=5).to_string(index=False))
    print(f"\nDemo terminada en {time.time() - t0:.0f} s. Salidas en {out_dir(cfg)}")


if __name__ == "__main__":
    main()
