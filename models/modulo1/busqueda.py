"""Búsqueda aleatoria de hiperparámetros (Bergstra y Bengio, 2012) para mlp o seq.

Cada ensayo entrena con search.epochs (parada temprana incluida) y se juzga por el MASE de
VALIDACIÓN; la prueba no se mira para elegir. Guarda outputs/search/<modelo>/resultados.csv
(una fila por configuración, con su tiempo) y mejor_config.yaml (config completo listo para
train.py / semillas.py). Si se interrumpe, al relanzarlo continúa con los ensayos que faltan.

Uso:
  python models/modulo1/busqueda.py --model mlp
  python models/modulo1/busqueda.py --model seq --set search.n_trials=40
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import yaml

from common import apply_overrides, base_parser, load_config, out_dir, save_json
from train import run


def muestrear(espacio: dict, n: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    vistos, ensayos = set(), []
    intentos = 0
    while len(ensayos) < n and intentos < 50 * n:
        intentos += 1
        t = {k: v[rng.integers(len(v))] for k, v in espacio.items()}
        clave = json.dumps(t, sort_keys=True)
        if clave not in vistos:
            vistos.add(clave)
            ensayos.append(t)
    return ensayos


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", choices=["mlp", "seq"], required=True)
    args = p.parse_args()
    cfg = load_config(args)
    sc = cfg["search"]
    base = dict(cfg)
    base["train"] = {**cfg["train"], "epochs": sc["epochs"]}
    ensayos = muestrear(sc["space"][args.model], int(sc["n_trials"]), int(sc["seed"]))
    sd = out_dir(cfg, "search", args.model)

    filas, t0 = [], time.time()
    for j, t in enumerate(ensayos):
        tag = f"search_{args.model}/trial_{j:02d}"
        mfile = out_dir(cfg, "runs", tag) / "metricas.json"
        if mfile.exists():
            res = json.loads(mfile.read_text(encoding="utf-8"))
        else:
            c = apply_overrides(base, [f"{k}={json.dumps(v)}" for k, v in t.items()])
            res = run(c, args.model, cfg["seed"], tag, save_model=False, verbose=False)
        filas.append({"ensayo": j, **{k: str(v) for k, v in t.items()}, "val_MASE": res["val"]["MASE"],
                      "val_MAE": res["val"]["MAE"], "val_cobertura": res["val"]["cobertura"],
                      "parametros": res["parametros_entrenables"], "epoca_mejor": res["epoca_mejor"],
                      "segundos": res["segundos_entrenamiento"]})
        print(f"[{j + 1}/{len(ensayos)}] val MASE={res['val']['MASE']:.4f}  {t}")

    df = pd.DataFrame(filas).sort_values("val_MASE")
    df.to_csv(sd / "resultados.csv", index=False)
    mejor = ensayos[int(df.iloc[0]["ensayo"])]
    final = apply_overrides({k: v for k, v in cfg.items() if not k.startswith("_")},
                            [f"{k}={json.dumps(v)}" for k, v in mejor.items()])
    final["paths"]["out_dir"] = cfg["_out_dir_base"]   # sin el sufijo /demo
    with open(sd / "mejor_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(final, f, allow_unicode=True, sort_keys=False)
    save_json({"modelo": args.model, "configuraciones_entrenadas": len(df),
               "segundos_totales": float(df["segundos"].sum()), "segundos_pared": time.time() - t0,
               "mejor": mejor, "val_MASE": float(df.iloc[0]["val_MASE"])}, sd / "resumen.json")
    print(f"\nMejor (val MASE={df.iloc[0]['val_MASE']:.4f}): {mejor}\nConfig: {sd / 'mejor_config.yaml'}")


if __name__ == "__main__":
    main()
