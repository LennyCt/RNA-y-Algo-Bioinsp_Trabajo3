"""Entrena la configuración final de una red con N semillas (30 por defecto) y resume media,
desviación estándar, mejor y peor valor de cada métrica de prueba.

Si se interrumpe, al relanzarlo continúa con las semillas que faltan.

Uso:
  python models/modulo1/semillas.py --model seq --config models/modulo1/outputs/search/seq/mejor_config.yaml
  python models/modulo1/semillas.py --model mlp --set seeds.n=5
"""
from __future__ import annotations

import json

import pandas as pd

from common import base_parser, load_config, out_dir, save_json
from train import run

METRICAS = ["MASE", "MAE", "RMSE", "cobertura", "pinball", "MASE_h1-7", "MASE_h8-14", "MASE_h15-30"]


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["mlp", "seq"], required=True)
    args = p.parse_args()
    cfg = load_config(args)
    tag = f"seeds_{args.model}"
    base = out_dir(cfg, "runs", tag)

    filas = []
    for seed in range(cfg["seeds"]["start"], cfg["seeds"]["start"] + int(cfg["seeds"]["n"])):
        mfile = base / f"seed_{seed:02d}" / "metricas.json"
        if mfile.exists():
            res = json.loads(mfile.read_text(encoding="utf-8"))
            print(f"semilla {seed}: ya existe (MASE={res['test']['MASE']:.4f})")
        else:
            res = run(cfg, args.model, seed, f"{tag}/seed_{seed:02d}", save_model=False, verbose=False)
            print(f"semilla {seed}: test MASE={res['test']['MASE']:.4f} MAE={res['test']['MAE']:.1f} "
                  f"cobertura={res['test']['cobertura']:.3f} ({res['segundos_entrenamiento']:.0f}s, época {res['epoca_mejor']})")
        filas.append({"semilla": seed, **{m: res["test"].get(m) for m in METRICAS},
                      "val_MASE": res["val"]["MASE"], "epoca_mejor": res["epoca_mejor"],
                      "segundos": res["segundos_entrenamiento"], "parametros": res["parametros_entrenables"]})

    df = pd.DataFrame(filas)
    df.to_csv(base / "por_semilla.csv", index=False)
    cols = METRICAS + ["epoca_mejor", "segundos"]
    resumen = df[cols].agg(["mean", "std", "min", "max"]).T
    resumen.columns = ["media", "desv_est", "min", "max"]
    print(resumen.round(4))
    save_json({"modelo": args.model, "n_semillas": len(df), "parametros_entrenables": int(df["parametros"].iloc[0]),
               "segundos_totales": float(df["segundos"].sum()), "resumen": resumen.to_dict(orient="index")},
              base / "resumen.json")


if __name__ == "__main__":
    main()
