"""Entrena la configuración final de una red con N semillas (30 por defecto) y resume
media, desviación estándar, mejor y peor valor de cada métrica.

Si se interrumpe, al relanzarlo continúa con las semillas que faltan.

Uso:
  python models/modulo2/semillas.py --model finetune --config models/modulo2/outputs/search/finetune/mejor_config.yaml
  python models/modulo2/semillas.py --model scratch --set seeds.n=5
  python models/modulo2/semillas.py --model scratch --demo
"""
from __future__ import annotations

import json

import pandas as pd

from common import base_parser, load_config, out_dir, save_json
from train import run


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["scratch", "finetune"], required=True)
    args = p.parse_args()
    cfg = load_config(args)
    n = 3 if cfg["_demo"] else cfg["seeds"]["n"]
    tag = f"seeds_{args.model}{'_demo' if cfg['_demo'] else ''}"
    base = out_dir(cfg, "runs", tag)

    rows = []
    for seed in range(cfg["seeds"]["start"], cfg["seeds"]["start"] + n):
        mfile = base / f"seed_{seed:02d}" / "metricas.json"
        if mfile.exists():
            res = json.loads(mfile.read_text(encoding="utf-8"))
            print(f"semilla {seed}: ya existe (F1={res['f1_macro']:.4f})")
        else:
            res = run(cfg, args.model, seed, f"{tag}/seed_{seed:02d}", save_model=False, verbose=False)
            print(f"semilla {seed}: acc={res['accuracy']:.4f} F1={res['f1_macro']:.4f} "
                  f"({res['segundos_entrenamiento']:.0f}s, época {res['epoca_mejor']})")
        rows.append({k: res[k] for k in ["semilla", "accuracy", "f1_macro", "epoca_mejor",
                                         "segundos_entrenamiento", "parametros_entrenables"]})

    df = pd.DataFrame(rows)
    df.to_csv(base / "por_semilla.csv", index=False)
    cols = ["accuracy", "f1_macro", "epoca_mejor", "segundos_entrenamiento"]
    summary = df[cols].agg(["mean", "std", "min", "max"]).T
    summary.columns = ["media", "desv_est", "min", "max"]
    print(summary.round(4))
    save_json({"modelo": args.model, "n_semillas": len(df),
               "parametros_entrenables": int(df.parametros_entrenables.iloc[0]),
               "segundos_totales": float(df.segundos_entrenamiento.sum()),
               "resumen": summary.to_dict(orient="index")}, base / "resumen.json")


if __name__ == "__main__":
    main()
